"""Automated headless/offscreen verification suite for ChimeraX-ESM-MSR (v0.6.0).

Run everything (unit + headless PyQt6 + real ChimeraX --offscreen integration + isolated wheel CLI):
    env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \\
      /usr/lib/ucsf-chimerax/bin/python3.11 -m pytest \\
      ChimeraX-ESM_MSR/tests/test_chimerax_esm_msr.py -v

Or run the ChimeraX-session integration tests directly inside ChimeraX:
    env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \\
      chimerax --offscreen --exit --script \\
      ChimeraX-ESM_MSR/tests/test_chimerax_esm_msr.py
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types
from unittest.mock import patch

import numpy as np

# Ensure ChimeraX user site-packages (e.g. pandas 3.x) and bundle src are importable
_BUNDLE_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _BUNDLE_ROOT / "src"
_REPO_ROOT = _BUNDLE_ROOT.parent

for _ver in ("1.11", "1.10", "1.9"):
    _user_sp = Path.home() / ".local" / "share" / "ChimeraX" / _ver / "lib" / "python3.11" / "site-packages"
    if _user_sp.is_dir() and str(_user_sp) not in sys.path:
        sys.path.append(str(_user_sp))


def _ensure_synthetic_pkg() -> str:
    pkg_name = "_test_chimerax_esm_msr_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_SRC_DIR)]
        sys.modules[pkg_name] = pkg
    return pkg_name


def _load_submodule(name: str):
    pkg_name = _ensure_synthetic_pkg()
    full = f"{pkg_name}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, _SRC_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_pure_modules():
    """Import pure-Python modules (parsing, fast_doubles, heatmap) without requiring ChimeraX session."""
    return _load_submodule("parsing"), _load_submodule("fast_doubles"), _load_submodule("heatmap")


def _load_bundle_modules():
    """Import src/parsing.py, src/commands.py, and src/tool.py as a synthetic package without installing."""
    parsing_mod = _load_submodule("parsing")
    _load_submodule("heatmap")
    commands_mod = _load_submodule("commands")
    tool_mod = _load_submodule("tool")
    return parsing_mod, tool_mod, commands_mod


# ---------------------------------------------------------------------------
# Deterministic synthetic fixtures
# ---------------------------------------------------------------------------

def _backbone_and_cb(atom_idx, resname, chain, resnum, icode, x0, y0, z0, bfac=20.0):
    lines = []
    coords = [
        ("N ", x0 + 0.000, y0 + 0.000, z0 + 0.000, "N"),
        ("CA", x0 + 1.458, y0 + 0.000, z0 + 0.000, "C"),
        ("C ", x0 + 2.009, y0 + 1.420, z0 + 0.000, "C"),
        ("O ", x0 + 1.246, y0 + 2.390, z0 + 0.000, "O"),
    ]
    if resname != "GLY":
        coords.append(("CB", x0 + 1.986, y0 - 0.760, z0 - 1.215, "C"))
    for aname, x, y, z, elem in coords:
        ic = icode if icode else " "
        lines.append(
            f"ATOM  {atom_idx:5d}  {aname:<3s} {resname:>3s} {chain:1s}"
            f"{resnum:4d}{ic:1s}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}          {elem:>2s}\n"
        )
        atom_idx += 1
    return atom_idx, lines


def generate_synthetic_fixtures(out_dir: str | Path) -> dict[str, Path]:
    """Create deterministic multi-chain PDB and 6 schema-accurate CSVs (incl. two-stage fast doubles)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pdb_path = out / "multi_chain_edge.pdb"
    atom_idx = 1
    lines = []
    # Chain A: negative resnum (-2), insertion code (15A), Glycine (16), close spatial spacing
    chain_a = [
        ("ALA", -2, ""),
        ("LEU", 14, ""),
        ("VAL", 15, ""),
        ("GLU", 15, "A"),
        ("GLY", 16, ""),
        ("TRP", 17, ""),
    ]
    for i, (rn, num, ic) in enumerate(chain_a):
        atom_idx, rlines = _backbone_and_cb(atom_idx, rn, "A", num, ic, i * 2.5, 0.0, 0.0)
        lines.extend(rlines)
    lines.append("TER\n")

    # Chain B: separate chain for multi-chain filtering & transparency isolation
    chain_b = [("ALA", 10, ""), ("VAL", 11, ""), ("LEU", 12, "")]
    for i, (rn, num, ic) in enumerate(chain_b):
        atom_idx, rlines = _backbone_and_cb(atom_idx, rn, "B", num, ic, i * 2.5, 10.0, 0.0)
        lines.extend(rlines)
    lines.append("TER\nEND\n")
    pdb_path.write_text("".join(lines), encoding="utf-8")

    # 1. Full singles+doubles matching current src/esm_msr/inference.py output schema
    full_csv = out / "singles_and_doubles.csv"
    full_csv.write_text(
        "pdb_file,code,chain,mut_type_renumbered,mut_type_pdb,"
        "wt_lora_pred_additive,wt_lora_dddg_pred,wt_lora_pred,"
        "mt_lora_pred_additive,mt_lora_dddg_pred,mt_lora_pred,"
        "combined_pred_additive,combined_dddg_pred,combined_pred,epi_pred,dist\n"
        f"{pdb_path},edge,A,A1V,A-2V,,0.0,1.20,,0.0,1.40,,0.0,1.30,0.0,\n"
        f"{pdb_path},edge,A,A1D,A-2D,,0.0,-0.40,,0.0,-0.60,,0.0,-0.50,0.0,\n"
        f"{pdb_path},edge,A,L2A,L14A,,0.0,-1.80,,0.0,-2.20,,0.0,-2.00,0.0,\n"
        f"{pdb_path},edge,A,L2I,L14I,,0.0,0.00,,0.0,0.00,,0.0,0.00,0.0,\n"
        f"{pdb_path},edge,A,V3I,V15I,,0.0,0.85,,0.0,0.95,,0.0,0.90,0.0,\n"
        f"{pdb_path},edge,A,E4K,E15AK,,0.0,1.50,,0.0,1.70,,0.0,1.60,0.0,\n"
        f"{pdb_path},edge,A,E4D,E15AD,,0.0,-0.90,,0.0,-1.10,,0.0,-1.00,0.0,\n"
        f"{pdb_path},edge,A,G5A,G16A,,0.0,0.70,,0.0,0.90,,0.0,0.80,0.0,\n"
        f"{pdb_path},edge,A,W6F,W17F,,0.0,-1.20,,0.0,-1.40,,0.0,-1.30,0.0,\n"
        # Doubles: epi_pred != combined_dddg_pred so metric selector can be verified
        f"{pdb_path},edge,A,A1V:E4K,A-2V:E15AK,2.70,0.0,2.70,3.10,1.60,4.30,2.90,0.60,3.50,0.80,7.5\n"
        f"{pdb_path},edge,A,L2A:G5A,L14A:G16A,-1.10,0.0,-1.10,-1.30,-1.80,-2.90,-1.20,-0.80,-2.00,-0.90,7.5\n"
        f"{pdb_path},edge,A,V3I:W6F,V15I:W17F,-0.35,0.0,-0.35,-0.45,1.20,0.85,-0.40,0.65,0.25,0.60,7.5\n"
        # Chain B rows
        f"{pdb_path},edge,B,A1V,A10V,,0.0,2.50,,0.0,2.50,,0.0,2.50,0.0,\n"
        f"{pdb_path},edge,B,V2L,V11L,,0.0,-2.50,,0.0,-2.50,,0.0,-2.50,0.0,\n"
        f"{pdb_path},edge,B,A1V:V2L,A10V:V11L,0.0,0.0,0.0,0.0,2.20,2.20,0.0,1.10,1.10,1.10,2.5\n",
        encoding="utf-8",
    )

    # 2. --skip_reverse output (only wt_lora_pred survives dropna)
    skip_rev_csv = out / "skip_reverse.csv"
    skip_rev_csv.write_text(
        "pdb_file,code,chain,mut_type_renumbered,mut_type_pdb,wt_lora_pred,combined_dddg_pred,epi_pred,mt_lora_dddg_pred\n"
        f"{pdb_path},edge,A,A1V,A-2V,1.25,0.0,0.0,0.0\n"
        f"{pdb_path},edge,A,E4K,E15AK,-0.75,0.0,0.0,0.0\n"
        f"{pdb_path},edge,A,G5A,G16A,0.00,0.0,0.0,0.0\n",
        encoding="utf-8",
    )

    # 3. Legacy CSV with combined_dddg_pred only
    legacy_csv = out / "legacy_dddg_only.csv"
    legacy_csv.write_text(
        "pdb_file,code,chain,mut_type_renumbered,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,combined_dddg_pred\n"
        f"{pdb_path},edge,A,L2A,L14A,-1.0,-1.2,-1.1,0.0\n"
        f"{pdb_path},edge,A,E4K,E15AK,1.1,1.3,1.2,0.0\n"
        f"{pdb_path},edge,A,L2A:E4K,L14A:E15AK,0.1,1.5,0.8,0.7\n",
        encoding="utf-8",
    )

    # 4. epi_pred only
    epi_only_csv = out / "epi_only.csv"
    epi_only_csv.write_text(
        "pdb_file,code,chain,mut_type_renumbered,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred\n"
        f"{pdb_path},edge,A,L2A,L14A,-1.0,-1.2,-1.1,0.0\n"
        f"{pdb_path},edge,A,E4K,E15AK,1.1,1.3,1.2,0.0\n"
        f"{pdb_path},edge,A,L2A:E4K,L14A:E15AK,0.1,1.5,0.8,0.95\n",
        encoding="utf-8",
    )

    # 5. Edge cases: case-duplicate columns, NaN, Inf, exact 0.0, malformed mutations
    edge_csv = out / "edge_nan_zero_dupcase.csv"
    edge_csv.write_text(
        "pdb_file,code,CHAIN,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,combined_dddg_pred\n"
        f"{pdb_path},edge,X,A,A-2V,0.0,0.0,0.0,0.0,0.0\n"
        f"{pdb_path},edge,X,A,L14A,nan,nan,nan,0.0,0.0\n"
        f"{pdb_path},edge,X,A,V15I,inf,-inf,inf,0.0,0.0\n"
        f"{pdb_path},edge,X,A,E15AK,1.1,1.3,1.2,0.0,0.0\n"
        f"{pdb_path},edge,X,A,BADMUT,0.5,0.5,0.5,0.0,0.0\n"
        f"{pdb_path},edge,X,A,A-2V:E15AK,1.1,2.0,1.55,nan,inf\n"
        f"{pdb_path},edge,X,A,E15AK:G16A,1.1,2.0,1.55,0.85,0.75\n",
        encoding="utf-8",
    )

    # 6. Unified two-stage fast_doubles CSV (Stage-1 singles with wt_lora_pred only + Stage-2 re-ranked doubles)
    two_stage_csv = out / "two_stage_fast_doubles.csv"
    two_stage_csv.write_text(
        "pdb_file,code,chain,mut_type_renumbered,mut_type_pdb,wt_lora_pred,mt_lora_pred,"
        "combined_pred,epi_pred,combined_dddg_pred,mt_lora_dddg_pred,dist,"
        "stage1_additive_pred,additive_rank,full_rank,rank_change\n"
        f"{pdb_path},edge,A,A1V,A-2V,1.20,,,0.0,0.0,0.0,,,,,\n"
        f"{pdb_path},edge,A,L2I,L14I,0.40,,,0.0,0.0,0.0,,,,,\n"
        f"{pdb_path},edge,A,V3I,V15I,0.90,,,0.0,0.0,0.0,,,,,\n"
        f"{pdb_path},edge,A,E4K,E15AK,1.50,,,0.0,0.0,0.0,,,,,\n"
        f"{pdb_path},edge,A,G5A,G16A,0.75,,,0.0,0.0,0.0,,,,,\n"
        f"{pdb_path},edge,A,W6F,W17F,0.60,,,0.0,0.0,0.0,,,,,\n"
        # Doubles: #1 (A-2V:E15AK), #2 (A-2V:V15I shares -2!), #3 (V15I:G16A disjoint), #4 (L14I:W17F disjoint)
        f"{pdb_path},edge,A,A1V:E4K,A-2V:E15AK,2.70,3.10,2.90,0.20,0.20,0.40,12.5,2.70,1,1,0\n"
        f"{pdb_path},edge,A,A1V:V3I,A-2V:V15I,2.10,2.70,2.40,0.30,0.30,0.60,9.5,2.10,2,2,0\n"
        f"{pdb_path},edge,A,V3I:G5A,V15I:G16A,1.65,2.55,2.10,0.45,0.45,0.90,11.0,1.65,4,3,1\n"
        f"{pdb_path},edge,A,L2I:W6F,L14I:W17F,1.00,2.20,1.60,0.60,0.60,1.20,14.2,1.00,5,4,1\n",
        encoding="utf-8",
    )

    # 7. Unified two-stage triples CSV (Stage-1 singles + Stage-2 re-ranked 3-mutants on 6-residue Chain A)
    two_stage_triples_csv = out / "two_stage_fast_triples.csv"
    two_stage_triples_csv.write_text(
        "pdb_file,code,chain,mut_type_renumbered,mut_type_pdb,wt_lora_pred,mt_lora_pred,"
        "combined_pred,epi_pred,dist,stage1_additive_pred,additive_rank,full_rank,rank_change\n"
        f"{pdb_path},edge,A,A1V,A-2V,1.20,,,0.0,,,,,\n"
        f"{pdb_path},edge,A,L2I,L14I,0.40,,,0.0,,,,,\n"
        f"{pdb_path},edge,A,V3I,V15I,0.90,,,0.0,,,,,\n"
        f"{pdb_path},edge,A,E4K,E15AK,1.50,,,0.0,,,,,\n"
        f"{pdb_path},edge,A,G5A,G16A,0.75,,,0.0,,,,,\n"
        f"{pdb_path},edge,A,W6F,W17F,0.60,,,0.0,,,,,\n"
        # Triples: #1 (A-2V:V15I:E15AK), #2 (A-2V:E15AK:G16A overlaps #1!), #3 (L14I:G16A:W17F disjoint with #1)
        f"{pdb_path},edge,A,A1V:V3I:E4K,A-2V:V15I:E15AK,3.60,4.20,3.90,0.30,2.50,3.60,1,1,0\n"
        f"{pdb_path},edge,A,A1V:E4K:G5A,A-2V:E15AK:G16A,3.45,3.85,3.65,0.20,2.50,3.45,2,2,0\n"
        f"{pdb_path},edge,A,L2I:G5A:W6F,L14I:G16A:W17F,1.75,2.75,2.25,0.50,2.50,1.75,4,3,1\n",
        encoding="utf-8",
    )

    return {
        "pdb": pdb_path,
        "full": full_csv,
        "skip_reverse": skip_rev_csv,
        "legacy_dddg": legacy_csv,
        "epi_only": epi_only_csv,
        "edge": edge_csv,
        "two_stage": two_stage_csv,
        "two_stage_triples": two_stage_triples_csv,
    }


# ---------------------------------------------------------------------------
# Part 1: Pure unit tests for parsing, fast_doubles, heatmap, palettes & env discovery
# ---------------------------------------------------------------------------

def test_parse_mut_string_edge_cases():
    parsing, _, _ = _load_pure_modules()

    m = parsing.parse_mut_string("G289A")
    assert len(m) == 1
    assert m[0] == {"wt": "G", "pos": 289, "icode": "", "pos_key": (289, ""), "mut": "A"}

    m_neg = parsing.parse_mut_string("G-2A")
    assert len(m_neg) == 1
    assert m_neg[0]["pos"] == -2 and m_neg[0]["icode"] == "" and m_neg[0]["pos_key"] == (-2, "")

    m_ic = parsing.parse_mut_string("A15AC")
    assert len(m_ic) == 1
    assert m_ic[0] == {"wt": "A", "pos": 15, "icode": "A", "pos_key": (15, "A"), "mut": "C"}

    m_dbl = parsing.parse_mut_string("a-2v:e15ak")
    assert len(m_dbl) == 2
    assert m_dbl[0]["pos_key"] == (-2, "") and m_dbl[0]["mut"] == "V"
    assert m_dbl[1]["pos_key"] == (15, "A") and m_dbl[1]["mut"] == "K"

    assert parsing.parse_mut_string("A12C:BADTOKEN") == []
    assert parsing.parse_mut_string("A15ABC") == []
    assert parsing.parse_mut_string("") == []
    assert parsing.parse_mut_string(None) == []
    assert parsing.parse_mut_string(float("nan")) == []

    assert parsing.format_res_pos((-2, "")) == "-2"
    assert parsing.format_res_pos((15, "A")) == "15A"
    assert parsing.format_res_pos((15, "a")) == "15A"


def test_parse_csv_all_synthetic_schemas(tmp_path):
    parsing, _, _ = _load_pure_modules()
    fx = generate_synthetic_fixtures(tmp_path)

    # 1. Full singles+doubles, Chain A filtering
    res_a = parsing.parse_esm_msr_csv(str(fx["full"]), target_chain="A", mode="MT epistasis")
    assert res_a.ok, res_a.error
    assert res_a.chains_in_csv == ["A", "B"]
    assert res_a.effective_score_col == "combined_pred"
    assert res_a.effective_epi_col == "epi_pred"
    assert res_a.n_singles == 9
    assert res_a.n_positions == 6
    assert res_a.n_doubles == 3
    assert res_a.all_singles_scores[("A", (14, ""), "I")] == 0.0
    assert res_a.residue_scores_data[("A", (-2, ""))] == (1.30, "V")
    assert res_a.residue_scores_data[("A", (15, "A"))] == (1.60, "K")
    assert ("B", (10, "")) not in res_a.residue_scores_data
    row_a2 = next(r for r in res_a.epistasis_rows if r["pos1_key"] == (-2, ""))
    assert np.isclose(row_a2["dddg_pred"], 0.80)

    res_dddg = parsing.parse_esm_msr_csv(
        str(fx["full"]), requested_epi_col="combined_dddg_pred", target_chain="A", mode="MT epistasis"
    )
    assert res_dddg.ok and res_dddg.effective_epi_col == "combined_dddg_pred"
    row_a2_d = next(r for r in res_dddg.epistasis_rows if r["pos1_key"] == (-2, ""))
    assert np.isclose(row_a2_d["dddg_pred"], 0.60)

    res_z = parsing.parse_esm_msr_csv(str(fx["full"]), target_chain="Z", mode="Singles")
    assert not res_z.ok and not res_z.chain_matched and res_z.chains_in_csv == ["A", "B"]
    assert "A, B" in res_z.error

    # 2. --skip_reverse auto-fallback to wt_lora_pred + preserves 0.0
    res_sr = parsing.parse_esm_msr_csv(str(fx["skip_reverse"]), requested_score_col="combined_pred", target_chain="A")
    assert res_sr.ok, res_sr.error
    assert res_sr.effective_score_col == "wt_lora_pred"
    assert res_sr.auto_fallback_score_col == "wt_lora_pred"
    assert res_sr.available_score_cols == {"wt_lora_pred"}
    assert res_sr.all_singles_scores[("A", (16, ""), "A")] == 0.0

    # 3. Legacy CSV (combined_dddg_pred only)
    res_leg = parsing.parse_esm_msr_csv(str(fx["legacy_dddg"]), target_chain="A", mode="MT epistasis")
    assert res_leg.ok and res_leg.effective_epi_col == "combined_dddg_pred"
    assert np.isclose(res_leg.epistasis_rows[0]["dddg_pred"], 0.7)

    # 4. epi_pred only
    res_epi = parsing.parse_esm_msr_csv(str(fx["epi_only"]), target_chain="A", mode="MT epistasis")
    assert res_epi.ok and res_epi.effective_epi_col == "epi_pred"
    assert np.isclose(res_epi.epistasis_rows[0]["dddg_pred"], 0.95)

    # 5. Edge CSV
    res_edge = parsing.parse_esm_msr_csv(str(fx["edge"]), target_chain="A", mode="MT epistasis")
    assert res_edge.ok, res_edge.error
    assert any("case-duplicate" in w for w in res_edge.warnings)
    assert res_edge.all_singles_scores[("A", (-2, ""), "V")] == 0.0
    assert res_edge.n_singles == 2
    assert res_edge.n_doubles == 1

    # 6. Unified two-stage CSV: Stage-1 singles use wt_lora_pred while Stage-2 doubles use combined_pred!
    res_ts = parsing.parse_esm_msr_csv(str(fx["two_stage"]), requested_score_col="combined_pred", target_chain="A")
    assert res_ts.ok, res_ts.error
    assert res_ts.is_two_stage_csv is True
    assert res_ts.singles_score_col == "wt_lora_pred"
    assert res_ts.effective_score_col == "combined_pred"
    assert res_ts.n_singles == 6 and res_ts.n_doubles == 4

    # Disjoint pair selection skips A-2V:V15I (shares -2 with #1 A-2V:E15AK)
    disjoint = parsing.select_top_m_pairs(res_ts, top_m=5, sort_by="combined_pred", diverse_positions=True)
    assert [p.mut_str for p in disjoint] == ["A-2V:E15AK", "V15I:G16A", "L14I:W17F"]
    assert [p.color_hex for p in disjoint] == list(parsing.CATEGORICAL_PAIR_PALETTE[:3])

    # Non-disjoint includes A-2V:V15I and marks (-2, '') as shared_positions
    all_pairs = parsing.select_top_m_pairs(res_ts, top_m=3, sort_by="combined_pred", diverse_positions=False)
    assert [p.mut_str for p in all_pairs] == ["A-2V:E15AK", "A-2V:V15I", "V15I:G16A"]
    assert (-2, "") in all_pairs[0].shared_positions and (-2, "") in all_pairs[1].shared_positions


def test_zero_pandas_import_and_heatmap_error_propagation(tmp_path):
    """Ensure parsing & heatmap work with pandas absent and heatmap never masks ImportErrors."""
    fx = generate_synthetic_fixtures(tmp_path)
    full_csv = fx["full"]
    hm_out = tmp_path / "nopd_hm.png"
    parsing_py = _SRC_DIR / "parsing.py"
    heatmap_py = _SRC_DIR / "heatmap.py"

    # 1. Fresh subprocess with pandas blocked (sys.modules['pandas'] = None)
    probe = (
        "import importlib.util, sys, types; "
        "sys.modules['pandas'] = None; "
        "pkg = types.ModuleType('_nopd_pkg'); "
        f"pkg.__path__ = [r'{_SRC_DIR}']; "
        "sys.modules['_nopd_pkg'] = pkg; "
        f"sp = importlib.util.spec_from_file_location('_nopd_pkg.parsing', r'{parsing_py}'); "
        "mp = importlib.util.module_from_spec(sp); sys.modules['_nopd_pkg.parsing'] = mp; sp.loader.exec_module(mp); "
        f"sh = importlib.util.spec_from_file_location('_nopd_pkg.heatmap', r'{heatmap_py}'); "
        "mh = importlib.util.module_from_spec(sh); sys.modules['_nopd_pkg.heatmap'] = mh; sh.loader.exec_module(mh); "
        f"res = mp.parse_esm_msr_csv(r'{full_csv}', target_chain='A', mode='MT epistasis'); "
        "assert res.ok and res.n_singles == 9 and len(res.epistasis_rows) == 3, res.error; "
        f"out = mh.export_mutational_heatmap(res, r'{hm_out}'); "
        "print('ZERO_PANDAS_OK', out)"
    )
    proc = subprocess.run([sys.executable, "-s", "-c", probe], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Zero-pandas probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_PANDAS_OK" in proc.stdout
    assert hm_out.is_file()

    # 2. If .parsing raises an ImportError inside a package, heatmap must surface it (not 'No module named parsing')
    err_probe = (
        "import importlib.util, sys, types\n"
        "pkg = types.ModuleType('_broken_pkg')\n"
        f"pkg.__path__ = [r'{_SRC_DIR}']\n"
        "sys.modules['_broken_pkg'] = pkg\n"
        "sys.modules['_broken_pkg.parsing'] = None\n"
        f"sh = importlib.util.spec_from_file_location('_broken_pkg.heatmap', r'{heatmap_py}')\n"
        "mh = importlib.util.module_from_spec(sh)\n"
        "sys.modules['_broken_pkg.heatmap'] = mh\n"
        "try:\n"
        "    sh.loader.exec_module(mh)\n"
        "except ImportError as exc:\n"
        "    print('EXC:', exc)\n"
        "    assert \"No module named 'parsing'\" not in str(exc), str(exc)\n"
    )
    proc2 = subprocess.run([sys.executable, "-s", "-c", err_probe], capture_output=True, text=True, timeout=30)
    assert proc2.returncode == 0, f"Error propagation check failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
    assert "EXC:" in proc2.stdout


def test_path_python_env_and_tqdm_helpers(tmp_path):
    parsing, _, _ = _load_pure_modules()

    resolved = parsing.resolve_user_path("LoRA_models/esm-msr-small/lora_seed1.safetensors", str(tmp_path))
    assert resolved == str(tmp_path / "LoRA_models" / "esm-msr-small" / "lora_seed1.safetensors")

    fake_py = tmp_path / "my_python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    prog, args, err = parsing.resolve_python_command(str(fake_py))
    assert err is None and prog == str(fake_py) and args == ["-u"]

    venv_dir = tmp_path / "fake_venv"
    (venv_dir / "bin").mkdir(parents=True)
    venv_py = venv_dir / "bin" / "python"
    venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
    prog, args, err = parsing.resolve_python_command(str(venv_dir))
    assert err is None and prog == str(venv_py) and args == ["-u"]

    prog, args, err = parsing.resolve_python_command("./does_not_exist_env", str(tmp_path))
    assert prog is None and err is not None and "does not exist" in err

    prog, args, err = parsing.resolve_python_command("")
    assert err is None and prog is not None and "-u" in args

    with patch("shutil.which", return_value="/usr/bin/conda"):
        prog, args, err = parsing.resolve_python_command("msr_venv")
        assert err is None and prog == "/usr/bin/conda"
        assert args == ["run", "--no-capture-output", "-n", "msr_venv", "python", "-u"]

    assert parsing.parse_tqdm_progress("Scoring:  42%|████      | 42/100 [00:05<00:07, 8.1it/s]") == 42
    assert parsing.parse_tqdm_progress("100%|██████████| 10/10 [00:01<00:00]") == 100
    assert parsing.parse_tqdm_progress("Loading checkpoint...") is None

    # Dependency-free hparams alpha reader (YAML, sibling hparams.yaml, JSON, fallback)
    hp_dir = tmp_path / "hp_test"
    hp_dir.mkdir()
    hp_yaml = hp_dir / "hparams.yaml"
    hp_yaml.write_text("lora_alpha_wt: 3.5\nlora_alpha_mt: 12.0\n", encoding="utf-8")
    fake_ckpt = hp_dir / "lora_seed1.safetensors"
    fake_ckpt.write_bytes(b"stub")
    assert parsing.read_hparams_lora_alphas(config_path=str(hp_yaml)) == (3.5, 12.0)
    assert parsing.read_hparams_lora_alphas(checkpoint_path=str(fake_ckpt)) == (3.5, 12.0)
    hp_json = hp_dir / "lora_cfg.json"
    hp_json.write_text('{"wt_config": {"lora_alpha": 6}, "mt_config": {"lora_alpha": 24}}', encoding="utf-8")
    assert parsing.read_hparams_lora_alphas(config_path=str(hp_json)) == (6.0, 24.0)
    assert parsing.read_hparams_lora_alphas(config_path=str(tmp_path / "missing.yaml")) == (4.0, 16.0)


def test_fast_doubles_exactness_filters_and_scaling(tmp_path):
    import pandas as pd

    _, fast_doubles, _ = _load_pure_modules()
    fx = generate_synthetic_fixtures(tmp_path)

    # 1. Exactness vs brute-force across negative resnums, icodes, Cys/Pro filters, min_seq_sep
    singles_rows = [
        ("p.pdb", "c", "A", "A1V", "A-2V", 1.50),
        ("p.pdb", "c", "A", "A1C", "A-2C", 1.45),
        ("p.pdb", "c", "A", "C2I", "C5I", 1.30),
        ("p.pdb", "c", "A", "P3A", "P6A", 1.25),
        ("p.pdb", "c", "A", "E4K", "E15AK", 1.20),
        ("p.pdb", "c", "A", "E4P", "E15AP", 1.15),
        ("p.pdb", "c", "A", "G5W", "G16W", 0.90),
        ("p.pdb", "c", "A", "W6Y", "W17Y", 0.70),
    ]
    sdf = pd.DataFrame(
        singles_rows,
        columns=["pdb_file", "code", "chain", "mut_type_renumbered", "mut_type_pdb", "wt_lora_pred"],
    )

    top_all = fast_doubles.select_top_n_additive_doubles(sdf, top_n=10)
    assert len(top_all) == 10
    assert top_all["additive_rank"].tolist() == list(range(1, 11))
    # Monotonically non-increasing and exact top pair is A-2V:C5I (1.50 + 1.30 = 2.80)
    sums = top_all["stage1_additive_pred"].to_numpy()
    assert np.all(np.diff(sums) <= 1e-12)
    assert top_all.iloc[0]["mut_type_pdb"] == "A-2V:C5I"
    assert np.isclose(top_all.iloc[0]["stage1_additive_pred"], 2.80)
    assert len(set(top_all["mut_type_pdb"])) == 10  # Zero duplicates

    # Cys/Pro filters exclude C5I, P6A, A-2C, E15AP
    top_filt = fast_doubles.select_top_n_additive_doubles(
        sdf, top_n=10, exclude_wt_cys=True, exclude_wt_pro=True, exclude_mut_cys=True, exclude_mut_pro=True
    )
    assert len(top_filt) == 6  # C(4, 2) = 6 valid pairs from {A-2V, E15AK, G16W, W17Y}
    assert top_filt.iloc[0]["mut_type_pdb"] == "A-2V:E15AK"
    assert all("C" not in m and "P" not in m for m in top_filt["mut_type_pdb"])

    # min_seq_sep excludes adjacent (16, 17)
    top_sep = fast_doubles.select_top_n_additive_doubles(
        sdf, top_n=10, exclude_wt_cys=True, exclude_wt_pro=True, exclude_mut_cys=True, exclude_mut_pro=True, min_seq_sep=2
    )
    assert "G16W:W17Y" not in set(top_sep["mut_type_pdb"])

    # Heavy-atom PDB distance filtering on multi_chain_edge.pdb
    allowed = fast_doubles.compute_allowed_pos_pairs_within_distance(str(fx["pdb"]), "A", 4.0)
    assert allowed is not None and len(allowed) > 0
    assert ((-2, ""), (17, "")) not in allowed  # Far apart (>10 A)

    # merge_stage1_and_stage2 computes full_rank and rank_change = additive_rank - full_rank
    sel3 = top_filt.head(3).copy()
    stage2 = pd.DataFrame({
        "pdb_file": ["tmp.pdb"] * 3,
        "code": ["c"] * 3,
        "chain": ["A"] * 3,
        "mut_type_pdb": sel3["mut_type_pdb"].tolist(),
        "wt_lora_pred": sel3["stage1_additive_pred"].tolist(),
        "mt_lora_pred": [2.0, 2.5, 4.0],
        "combined_pred": [2.1, 2.3, 3.2],  # Reverse order of Stage-1!
        "epi_pred": [-0.6, -0.1, +1.0],
        "dist": [12.0, 14.0, 16.0],
    })
    unified, reranked = fast_doubles.merge_stage1_and_stage2(sdf, sel3, stage2, original_pdb_file="orig.pdb")
    assert len(reranked) == 3
    assert reranked.iloc[0]["full_rank"] == 1
    assert reranked.iloc[0]["additive_rank"] == 3
    assert reranked.iloc[0]["rank_change"] == 2
    assert len(unified) == len(sdf) + 3
    assert (unified["pdb_file"] == "orig.pdb").all()

    # 2. Scaling test: 1,900 singles (~1.8M pairs) -> top_n=100,000 in well under 2 seconds!
    rng = np.random.default_rng(42)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    big_muts = [f"A{pos}{aa}" for pos in range(1, 101) for aa in aas[:19]]
    big_df = pd.DataFrame({
        "pdb_file": "big.pdb",
        "code": "big",
        "chain": "A",
        "mut_type_pdb": big_muts,
        "wt_lora_pred": rng.normal(0.0, 1.0, size=len(big_muts)),
    })
    t0 = time.perf_counter()
    res_100k = fast_doubles.select_top_n_additive_doubles(big_df, top_n=100_000)
    elapsed = time.perf_counter() - t0
    assert len(res_100k) == 100_000
    assert elapsed < 3.0, f"select_top_n_additive_doubles(100_000) took {elapsed:.2f}s"
    vals = res_100k["stage1_additive_pred"].to_numpy()
    assert np.all(np.diff(vals) <= 1e-12)
    assert res_100k["mut_type_pdb"].nunique() == 100_000


def test_fast_multis_exactness_cliques_scaling_and_pipeline(tmp_path):
    """Verify exact brute-force parity, clique A*, 10-mutant scaling, mocked main(), and multi parsing/card."""
    import itertools
    import pandas as pd
    import pytest
    from PIL import Image

    parsing, fast_doubles, heatmap = _load_pure_modules()
    fx = generate_synthetic_fixtures(tmp_path)

    # Synthetic protein with 7 distinct positions (incl. negative index, icode, Cys/Pro, ties, multi-muts/pos)
    rows = [
        ("p.pdb", "c", "A", "A1V", "A-2V", 1.50),
        ("p.pdb", "c", "A", "A1I", "A-2I", 1.10),
        ("p.pdb", "c", "A", "A1C", "A-2C", 1.45),
        ("p.pdb", "c", "A", "L2I", "L14I", 1.30),
        ("p.pdb", "c", "A", "L2V", "L14V", 0.85),
        ("p.pdb", "c", "A", "V3L", "V15L", 1.25),
        ("p.pdb", "c", "A", "V3P", "V15P", 1.20),
        ("p.pdb", "c", "A", "E4K", "E15AK", 1.25),  # Exact tie with V15L!
        ("p.pdb", "c", "A", "E4R", "E15AR", 0.70),
        ("p.pdb", "c", "A", "G5A", "G16A", 0.95),
        ("p.pdb", "c", "A", "W6F", "W17F", 0.80),
        ("p.pdb", "c", "A", "C7A", "C20A", 1.40),
    ]
    sdf = pd.DataFrame(
        rows,
        columns=["pdb_file", "code", "chain", "mut_type_renumbered", "mut_type_pdb", "wt_lora_pred"],
    )

    def _brute_force_top_k(df, order, top_n, min_seq_sep=1, allowed_pairs=None, ex_cp=False):
        parsed_entries = []
        for r in df.itertuples(index=False):
            p = fast_doubles._parse_single_mut_token(r.mut_type_pdb)
            wt, num, ic, mt = p
            if ex_cp and (wt in ("C", "P") or mt in ("C", "P")):
                continue
            parsed_entries.append((float(r.wt_lora_pred), (num, ic), r.mut_type_pdb, r.mut_type_renumbered))
        by_pos = {}
        for e in parsed_entries:
            by_pos.setdefault(e[1], []).append(e)
        pos_list = sorted(by_pos.keys())
        combos = []
        for pcombo in itertools.combinations(pos_list, order):
            ok = True
            for a in range(order):
                for b in range(a + 1, order):
                    if min_seq_sep > 1 and abs(pcombo[a][0] - pcombo[b][0]) < min_seq_sep:
                        ok = False
                        break
                    if allowed_pairs is not None:
                        pair = (pcombo[a], pcombo[b]) if pcombo[a] < pcombo[b] else (pcombo[b], pcombo[a])
                        if pair not in allowed_pairs:
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                continue
            for mcombo in itertools.product(*(by_pos[pk] for pk in pcombo)):
                tot = sum(x[0] for x in mcombo)
                m_pdb = ":".join(x[2] for x in mcombo)
                combos.append((tot, m_pdb))
        combos.sort(key=lambda t: (-t[0], t[1]))
        return combos[:top_n]

    # 1. Exactness vs brute force across orders 2, 3, 4, 5 (unconstrained + Cys/Pro filtered)
    for k in (2, 3, 4, 5):
        got = fast_doubles.select_top_n_additive_multis(
            sdf, top_n=40, order=k,
            exclude_wt_cys=True, exclude_wt_pro=True, exclude_mut_cys=True, exclude_mut_pro=True,
        )
        ref = _brute_force_top_k(sdf, k, top_n=40, ex_cp=True)
        assert len(got) == len(ref) and len(got) > 0, f"Order {k} count mismatch: {len(got)} vs {len(ref)}"
        assert got["mut_type_pdb"].nunique() == len(got)
        assert np.allclose(got["stage1_additive_pred"].to_numpy(), [x[0] for x in ref], atol=1e-12)
        # Every returned k-mutant has exactly k distinct positions in canonical ascending PDB order
        for ms in got["mut_type_pdb"].tolist():
            toks = ms.split(":")
            assert len(toks) == k
            pks = [(fast_doubles._parse_single_mut_token(t)[1], fast_doubles._parse_single_mut_token(t)[2]) for t in toks]
            assert len(set(pks)) == k and pks == sorted(pks)

    # 2. Exactness with min_seq_sep in (1, 2) and sparse distance-clique allowed_pos_pairs (orders 3 & 4)
    # Graph has 4-clique {(-2,''), (14,''), (16,''), (20,'')} (all gaps >= 2),
    # 4-clique {(-2,''), (14,''), (15,'A'), (17,'')} (pruned when min_seq_sep=2), and triangle {(15,''), (17,''), (20,'')}.
    sparse_edges = [
        ((-2, ""), (14, "")), ((-2, ""), (16, "")), ((-2, ""), (20, "")),
        ((14, ""), (16, "")), ((14, ""), (20, "")), ((16, ""), (20, "")),
        ((-2, ""), (15, "A")), ((-2, ""), (17, "")),
        ((14, ""), (15, "A")), ((14, ""), (17, "")), ((15, "A"), (17, "")),
        ((15, ""), (17, "")), ((15, ""), (20, "")), ((17, ""), (20, "")),
    ]
    allowed_set = {(a, b) if a < b else (b, a) for a, b in sparse_edges}
    for sep in (1, 2):
        for k in (3, 4):
            got_c = fast_doubles.select_top_n_additive_multis(
                sdf, top_n=50, order=k, min_seq_sep=sep, allowed_pos_pairs=allowed_set
            )
            ref_c = _brute_force_top_k(sdf, k, top_n=50, min_seq_sep=sep, allowed_pairs=allowed_set)
            assert len(got_c) == len(ref_c) and len(got_c) > 0, (
                f"Constrained order={k} sep={sep}: {len(got_c)} vs {len(ref_c)}"
            )
            assert got_c["mut_type_pdb"].nunique() == len(got_c)
            assert np.allclose(got_c["stage1_additive_pred"].to_numpy(), [x[0] for x in ref_c], atol=1e-12)

    # Unconstrained min_seq_sep=2 for order 3 also matches brute force
    got_sep3 = fast_doubles.select_top_n_additive_multis(sdf, top_n=30, order=3, min_seq_sep=2)
    ref_sep3 = _brute_force_top_k(sdf, 3, top_n=30, min_seq_sep=2)
    assert len(got_sep3) == len(ref_sep3)
    assert np.allclose(got_sep3["stage1_additive_pred"].to_numpy(), [x[0] for x in ref_sep3], atol=1e-12)

    # Empty clique (order=5 on max-4-clique graph) & fewer-than-k positions & invalid order bounds
    assert fast_doubles.select_top_n_additive_multis(sdf, top_n=10, order=5, allowed_pos_pairs=allowed_set).empty
    assert fast_doubles.select_top_n_additive_multis(sdf.head(3), top_n=10, order=4).empty
    with pytest.raises(ValueError):
        fast_doubles.select_top_n_additive_multis(sdf, top_n=10, order=1)
    with pytest.raises(ValueError):
        fast_doubles.select_top_n_additive_multis(sdf, top_n=10, order=11)

    # 3. High-order scalability: order=10 on 60 residues (1,140 singles) -> top 1,000 in < 2 seconds
    rng = np.random.default_rng(123)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    muts_60 = [f"A{pos}{aa}" for pos in range(1, 61) for aa in aas[:19]]
    scores_60 = rng.normal(0.0, 1.0, size=len(muts_60))
    df_60 = pd.DataFrame({
        "pdb_file": "p60.pdb", "code": "p60", "chain": "A",
        "mut_type_pdb": muts_60, "wt_lora_pred": scores_60,
    })
    t0 = time.perf_counter()
    top10 = fast_doubles.select_top_n_additive_multis(df_60, top_n=1000, order=10)
    elapsed10 = time.perf_counter() - t0
    assert len(top10) == 1000
    assert elapsed10 < 2.0, f"order=10 top_n=1000 took {elapsed10:.2f}s"
    assert top10["mut_type_pdb"].nunique() == 1000
    vals10 = top10["stage1_additive_pred"].to_numpy()
    assert np.all(np.diff(vals10) <= 1e-12)
    # Top-1 10-mutant must equal the exact sum of the 10 best single-position maximums
    per_pos_best = sorted(
        [float(np.max(scores_60[i * 19:(i + 1) * 19])) for i in range(60)],
        reverse=True,
    )
    assert np.isclose(vals10[0], sum(per_pos_best[:10]), atol=1e-12)
    for ms in top10["mut_type_pdb"].head(20).tolist():
        toks = ms.split(":")
        assert len(toks) == 10
        nums = [fast_doubles._parse_single_mut_token(t)[1] for t in toks]
        assert len(set(nums)) == 10 and nums == sorted(nums)

    # 4. Mocked two-stage fast_doubles.main(--order 3): computes min pairwise dist across 3 sites
    fake_repo = tmp_path / "fake_repo_triples"
    (fake_repo / "src" / "esm_msr").mkdir(parents=True)
    (fake_repo / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")
    out_triples = tmp_path / "mocked_triples.csv"

    def _fake_triples_stage(cmd, cwd, env, stage_label):
        out_p = cmd[cmd.index("--output_csv") + 1]
        if "--mode" in cmd:
            pd.DataFrame({
                "pdb_file": [str(fx["pdb"])] * 6,
                "code": ["edge"] * 6,
                "chain": ["A"] * 6,
                "mut_type_renumbered": ["A1V", "L2I", "V3I", "E4K", "G5A", "W6F"],
                "mut_type_pdb": ["A-2V", "L14I", "V15I", "E15AK", "G16A", "W17F"],
                "wt_lora_pred": [1.2, 0.4, 0.9, 1.5, 0.75, 0.6],
            }).to_csv(out_p, index=False)
        else:
            s2_in = pd.read_csv(cmd[cmd.index("--input_csv") + 1])
            assert all(len(m.split(":")) == 3 for m in s2_in["mut_type_pdb"].tolist())
            # Deliberately omit 'dist' column just like inference.py does for len(muts) >= 3
            s2_out = s2_in.copy()
            s2_out["wt_lora_pred"] = np.linspace(3.6, 2.0, len(s2_out))
            s2_out["mt_lora_pred"] = np.linspace(3.0, 4.5, len(s2_out))
            s2_out["combined_pred"] = 0.5 * (s2_out["wt_lora_pred"] + s2_out["mt_lora_pred"])
            s2_out["epi_pred"] = s2_out["combined_pred"] - s2_out["wt_lora_pred"]
            s2_out.to_csv(out_p, index=False)

    with patch.object(fast_doubles, "_run_inference_stage", side_effect=_fake_triples_stage):
        rc = fast_doubles.main([
            "--repo_dir", str(fake_repo),
            "--pdb_file", str(fx["pdb"]),
            "--code", "edge",
            "--chain", "A",
            "--output_csv", str(out_triples),
            "--order", "3",
            "--top_n", "5",
            "--zero_shot",
            "--device", "cpu",
            "--model_dtype", "float32",
        ])
    assert rc == 0 and out_triples.is_file()
    df_t = pd.read_csv(out_triples)
    tri_rows = df_t[df_t["mut_type_pdb"].str.contains(":")]
    assert len(tri_rows) == 5
    assert all(len(m.split(":")) == 3 for m in tri_rows["mut_type_pdb"].tolist())
    assert "dist" in tri_rows.columns and tri_rows["dist"].notna().all() and (tri_rows["dist"] > 0).all()

    with pytest.raises(SystemExit):
        fast_doubles.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]),
            "--output_csv", str(out_triples), "--order", "11", "--zero_shot",
        ])

    # 5. Parsing & Pair Legend Card export for triples and 6-mutants (wrapped rows)
    parsed_tri = parsing.parse_esm_msr_csv(str(fx["two_stage_triples"]), requested_score_col="combined_pred", target_chain="A")
    assert parsed_tri.ok, parsed_tri.error
    assert parsed_tri.n_singles == 6 and parsed_tri.n_doubles == 0
    assert parsed_tri.n_multis == 3 and parsed_tri.n_higher_order == 3 and parsed_tri.multi_orders == [3]
    # Higher-order triples also populate epistasis_rows with full mutations/positions metadata!
    assert len(parsed_tri.epistasis_rows) == 3
    assert all(er["n_mut"] == 3 and len(er["mutations"]) == 3 and len(er["positions"]) == 3 for er in parsed_tri.epistasis_rows)
    disjoint_tri = parsing.select_top_m_pairs(parsed_tri, top_m=5, sort_by="combined_pred", diverse_positions=True)
    assert [p.mut_str for p in disjoint_tri] == ["A-2V:V15I:E15AK", "L14I:G16A:W17F"]
    assert all(p.n_mut == 3 and len(p.site_entries()) == 3 for p in disjoint_tri)

    tri_card = tmp_path / "triples_card.png"
    heatmap.export_pair_legend_card(disjoint_tri, str(tri_card), dpi=120)
    assert tri_card.is_file() and np.array(Image.open(tri_card)).shape[0] > 100

    # 6-mutant card wrapping check
    hex_csv = tmp_path / "six_mut.csv"
    hex_csv.write_text(
        "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,dist,"
        "stage1_additive_pred,additive_rank,full_rank,rank_change\n"
        f"{fx['pdb']},edge,A,A-2V:L14I:V15I:E15AK:G16A:W17F,5.35,6.05,5.70,0.35,2.50,5.35,1,1,0\n",
        encoding="utf-8",
    )
    parsed_hex = parsing.parse_esm_msr_csv(str(hex_csv), requested_score_col="combined_pred", target_chain="A")
    assert parsed_hex.ok and parsed_hex.multi_orders == [6] and parsed_hex.auto_fallback_mode == "Top-M Ranked Pairs"
    hex_pairs = parsing.select_top_m_pairs(parsed_hex, top_m=5, sort_by="combined_pred", diverse_positions=True)
    assert len(hex_pairs) == 1 and hex_pairs[0].n_mut == 6
    hex_card = tmp_path / "hex_card.png"
    heatmap.export_pair_legend_card(hex_pairs, str(hex_card), dpi=120)
    assert hex_card.is_file() and hex_card.stat().st_size > 1000


def test_combinatorial_screen_deterministic_mcmc_and_pipeline(tmp_path, capsys):
    """Verify Mode 5 deterministic enumeration, exact Hastings-corrected MCMC, and mocked pipeline end-to-end."""
    import math
    import pandas as pd
    import pytest
    from PIL import Image

    parsing, _, heatmap = _load_pure_modules()
    comb = _load_submodule("combinatorial_screen")
    fx = generate_synthetic_fixtures(tmp_path)

    # 1. Position parsing & exact DP combinatorial_space_size (both parsing.py and combinatorial_screen.py)
    assert comb.parse_positions_spec("-2, 14, 15a, 14, 15A") == ["-2", "14", "15A"]
    assert parsing.parse_combinatorial_positions("-2, 14, 15a, BAD!") == (["-2", "14", "15A"], ["BAD!"])
    with pytest.raises(ValueError):
        comb.parse_positions_spec("12, BADPOS")

    for k in range(1, 7):
        assert comb.combinatorial_space_size(k) == (20**k - 1)
        assert parsing.combinatorial_space_size(k) == (20**k - 1)
    assert comb.combinatorial_space_size(5, max_mutations=2) == 5 * 19 + 10 * (19**2)
    assert parsing.combinatorial_space_size(5, max_mutations=2) == 3705
    assert comb.combinatorial_space_size(3, max_mutations=3, mut_counts_per_pos=[19, 18, 17]) == (20 * 19 * 18 - 1)

    # 2. Deterministic enumeration & Cys/Pro filter behavior
    wt_seq = "ACPGW"
    seq_to_pdb = {1: "-2", 2: "14", 3: "15", 4: "15A", 5: "16"}
    sites_all = comb.build_site_specs([1, 4], wt_seq, seq_to_pdb)
    vars_2_full = comb.enumerate_combinatorial_variants(sites_all, max_mutations=None)
    assert len(vars_2_full) == 399 and len(set(vars_2_full)) == 399
    vars_2_cap1 = comb.enumerate_combinatorial_variants(sites_all, max_mutations=1)
    assert len(vars_2_cap1) == 38

    sites_3 = comb.build_site_specs([1, 4, 5], wt_seq, seq_to_pdb)
    vars_3_cap2 = comb.enumerate_combinatorial_variants(sites_3, max_mutations=2)
    assert len(vars_3_cap2) == 3 * 19 + 3 * (19**2)  # 1,140
    assert all(
        sum(aa != s.wt_aa for aa, s in zip(st, sites_3)) <= 2 for st in vars_3_cap2
    )

    # exclude_mut_cys/pro retains WT Cys (pos 2) and WT Pro (pos 3) while blocking mutations TO C/P
    sites_mut_cp = comb.build_site_specs([1, 2, 3], wt_seq, seq_to_pdb, exclude_mut_cys=True, exclude_mut_pro=True)
    assert [s.seq_pos for s in sites_mut_cp] == [1, 2, 3]
    assert all("C" not in s.mut_aas and "P" not in s.mut_aas for s in sites_mut_cp)
    assert len(sites_mut_cp[0].mut_aas) == 17  # WT=A -> 19 - 2
    assert len(sites_mut_cp[1].mut_aas) == 18  # WT=C -> 19 - 1 (P only)

    # 3. Exact detailed balance check for Hastings-corrected MCMC with max_mutations < k!
    # Tiny 2-site space with 2 mutant AAs per site and max_mutations=1 (5 states total: WT has degree 4, each 1-mut has degree 2).
    toy_sites = [
        comb.SiteSpec(seq_pos=1, pdb_label="1", wt_aa="A", mut_aas=("V", "L")),
        comb.SiteSpec(seq_pos=2, pdb_label="2", wt_aa="G", mut_aas=("I", "F")),
    ]
    toy_energy = {
        ("A", "G"): 0.0,
        ("V", "G"): 0.8,
        ("L", "G"): -0.3,
        ("A", "I"): 1.2,
        ("A", "F"): 0.2,
    }

    def _toy_scorer(states):
        return [
            {"wt_lora_pred": toy_energy[st], "mt_lora_pred": toy_energy[st], "combined_pred": toy_energy[st], "epi_pred": 0.0}
            for st in states
        ]

    res_db = comb.run_combinatorial_mcmc(
        toy_sites, _toy_scorer, temperature=1.0, steps=4000, n_chains=4, max_mutations=1, seed=7
    )
    # Verify Hamming cap strictly respected (no 2-mutants ever evaluated!)
    assert all(sum(a != s.wt_aa for a, s in zip(st, toy_sites)) <= 1 for st in res_db["records"])
    # Compare empirical non-WT visit distribution to exact conditional Boltzmann distribution pi(x | x != WT)
    non_wt_states = [st for st in toy_energy if st != ("A", "G")]
    z_non_wt = sum(math.exp(toy_energy[st] / 1.0) for st in non_wt_states)
    tot_vis = sum(res_db["visit_counts"].get(st, 0) for st in non_wt_states)
    assert tot_vis > 5000
    for st in non_wt_states:
        p_emp = res_db["visit_counts"].get(st, 0) / tot_vis
        p_exact = math.exp(toy_energy[st] / 1.0) / z_non_wt
        assert abs(p_emp - p_exact) < 0.04, f"Detailed balance drift at {st}: emp={p_emp:.4f} vs exact={p_exact:.4f}"

    # 4. Temperature, caching, Hamming cap, and reproducibility on a 5-site epistatic landscape
    sites_5 = comb.build_site_specs([1, 2, 3, 4, 5], "ALVEG", {1: "-2", 2: "14", 3: "15", 4: "15A", 5: "16"})
    target_opt = ("V", "I", "L", "K", "G")  # 4-mutant planted peak
    eval_seen = []

    def _epistatic_scorer(states):
        out = []
        for st in states:
            eval_seen.append(st)
            # Single-site additive + positive pairwise/higher-order bonus near target_opt
            add = sum(0.8 if st[i] == target_opt[i] else (-0.4 if st[i] != sites_5[i].wt_aa else 0.0) for i in range(5))
            matches = sum(1 for i in range(4) if st[i] == target_opt[i])
            epi = 1.5 if matches >= 3 else (0.4 if matches == 2 else 0.0)
            comb_v = add + epi
            out.append({"wt_lora_pred": add, "mt_lora_pred": add + 2.0 * epi, "combined_pred": comb_v, "epi_pred": epi})
        return out

    # Reproducibility + caching check
    eval_seen.clear()
    m_a = comb.run_combinatorial_mcmc(sites_5, _epistatic_scorer, temperature=0.5, steps=60, n_chains=6, max_mutations=3, seed=99)
    n_calls_a = len(eval_seen)
    assert n_calls_a == len(set(eval_seen)), "Score cache must prevent duplicate model evaluations!"
    assert all(sum(a != s.wt_aa for a, s in zip(st, sites_5)) <= 3 for st in m_a["records"])
    assert m_a["cache_hits"] >= 0

    m_b = comb.run_combinatorial_mcmc(sites_5, _epistatic_scorer, temperature=0.5, steps=60, n_chains=6, max_mutations=3, seed=99)
    assert m_a["best_state"] == m_b["best_state"]
    assert np.isclose(m_a["best_energy"], m_b["best_energy"])
    assert m_a["total_accepted"] == m_b["total_accepted"] and m_a["model_evals"] == m_b["model_evals"]

    # T=0.0 greedy vs low T vs high T acceptance ordering
    m_greedy = comb.run_combinatorial_mcmc(sites_5, _epistatic_scorer, temperature=0.0, steps=60, n_chains=6, seed=11)
    m_low = comb.run_combinatorial_mcmc(sites_5, _epistatic_scorer, temperature=0.05, steps=60, n_chains=6, seed=11)
    m_high = comb.run_combinatorial_mcmc(sites_5, _epistatic_scorer, temperature=5.0, steps=60, n_chains=6, seed=11)
    assert m_high["acceptance_rate"] > m_low["acceptance_rate"]
    assert m_high["acceptance_rate"] > m_greedy["acceptance_rate"]
    assert m_greedy["best_energy"] > 1.0

    # 5. Mocked combinatorial_screen.main(): Deterministic (2 pos), Deterministic max_mutations=1, MCMC (5 pos >4 warning), and --skip_reverse
    fake_repo = tmp_path / "fake_repo_comb"
    (fake_repo / "src" / "esm_msr").mkdir(parents=True)
    (fake_repo / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")

    mock_wt_seq = "ALVEGW"
    mock_seq_to_pdb = {1: "-2", 2: "14", 3: "15", 4: "15A", 5: "16", 6: "17"}
    mock_pdb_to_seq = {v: k for k, v in mock_seq_to_pdb.items()}
    mock_dist = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]).astype(float) * 2.5

    def _mock_score_muts(muts_list, *, skip_reverse=False, quiet=True):
        out = []
        for muts in muts_list:
            wt_s = sum((ord(m) - ord(w)) * 0.05 + 0.1 * p for w, p, m in muts)
            if skip_reverse:
                out.append({"wt_lora_pred": wt_s, "mt_lora_pred": float("nan"), "combined_pred": float("nan"), "epi_pred": float("nan")})
            else:
                epi_s = 0.0 if len(muts) == 1 else 0.25 * (len(muts) - 1)
                comb_s = wt_s + epi_s
                out.append({"wt_lora_pred": wt_s, "mt_lora_pred": wt_s + 2.0 * epi_s, "combined_pred": comb_s, "epi_pred": epi_s})
        return out

    mock_ctx = {
        "wt_seq": mock_wt_seq,
        "seq_to_pdb": mock_seq_to_pdb,
        "pdb_to_seq": mock_pdb_to_seq,
        "dist_matrix": mock_dist,
        "has_wt_cache": True,
        "score_mut_tuples": _mock_score_muts,
    }

    with (
        patch.object(comb, "_prepare_stage_structure", return_value=(str(fx["pdb"]), "A")),
        patch.object(comb, "_load_model_and_scorer", return_value=mock_ctx),
    ):
        # (a) Deterministic 2 positions -> 399 non-WT variants (38 singles + 361 doubles)
        out_det = tmp_path / "comb_det_2pos.csv"
        rc = comb.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--positions=-2,15A", "--strategy", "deterministic", "--output_csv", str(out_det),
            "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc == 0 and out_det.is_file()
        df_det = pd.read_csv(out_det)
        assert len(df_det) == 399
        assert int((df_det["n_mut"] == 1).sum()) == 38 and int((df_det["n_mut"] == 2).sum()) == 361
        parsed_det = parsing.parse_esm_msr_csv(str(out_det), requested_score_col="combined_pred", target_chain="A")
        assert parsed_det.ok and parsed_det.n_singles == 38 and parsed_det.n_doubles == 361

        # (b) Deterministic 2 positions with max_mutations=1 -> 38 singles only
        out_det1 = tmp_path / "comb_det_cap1.csv"
        rc1 = comb.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--positions=-2,15A", "--strategy", "deterministic", "--max_mutations", "1",
            "--output_csv", str(out_det1), "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc1 == 0 and len(pd.read_csv(out_det1)) == 38

        # (c) MCMC 5 positions (>4 emits exponential warning!) with max_mutations=3
        out_mcmc = tmp_path / "comb_mcmc_5pos.csv"
        capsys.readouterr()
        rc_m = comb.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--positions=-2,14,15,15A,16", "--strategy", "mcmc", "--max_mutations", "3",
            "--temperature", "0.5", "--mcmc_steps", "15", "--mcmc_chains", "4", "--seed", "42",
            "--output_csv", str(out_mcmc), "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        captured = capsys.readouterr().out
        assert rc_m == 0 and out_mcmc.is_file()
        assert "WARNING: 5 positions selected" in captured
        df_m = pd.read_csv(out_mcmc)
        assert (df_m["n_mut"] <= 3).all()
        assert "mcmc_visits" in df_m.columns and "mcmc_first_step" in df_m.columns
        # All 5 * 19 = 95 singles preserved cleanly in parsing.py even when MCMC visits some singles!
        parsed_m = parsing.parse_esm_msr_csv(str(out_mcmc), requested_score_col="combined_pred", target_chain="A")
        assert parsed_m.ok, parsed_m.error
        assert parsed_m.n_singles == 95
        assert parsed_m.n_multis >= 1
        top_m_mcmc = parsing.select_top_m_pairs(parsed_m, top_m=5, sort_by="combined_pred", diverse_positions=False)
        assert len(top_m_mcmc) >= 1
        mcmc_card = tmp_path / "mcmc_card.png"
        heatmap.export_pair_legend_card(top_m_mcmc, str(mcmc_card), dpi=120)
        assert mcmc_card.is_file() and np.array(Image.open(mcmc_card)).shape[0] > 100

        # (d) Deterministic with --skip_reverse drops combined_pred/mt_lora_pred/epi_pred cleanly
        out_sr = tmp_path / "comb_det_skiprev.csv"
        rc_sr = comb.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--positions=-2,15A", "--strategy", "deterministic", "--skip_reverse",
            "--output_csv", str(out_sr), "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc_sr == 0
        df_sr = pd.read_csv(out_sr)
        assert "wt_lora_pred" in df_sr.columns and "combined_pred" not in df_sr.columns and "epi_pred" not in df_sr.columns
        parsed_sr = parsing.parse_esm_msr_csv(str(out_sr), requested_score_col="combined_pred", target_chain="A")
        assert parsed_sr.ok and parsed_sr.effective_score_col == "wt_lora_pred"
        assert parsed_sr.n_singles == 38 and parsed_sr.n_doubles == 361


def test_backbone_mutations_resolver_pipelines_and_csv_parsing(tmp_path):
    """Verify fixed backbone mutations (Mutated bg & Original WT compound) across all runners and Tab 2 parsing."""
    import math
    import pandas as pd
    import pytest
    from PIL import Image

    parsing, fast_doubles, heatmap = _load_pure_modules()
    bb_mod = _load_submodule("backbone_screen")
    comb = _load_submodule("combinatorial_screen")
    fx = generate_synthetic_fixtures(tmp_path)

    # 1. Dependency-free GUI parser (parsing.py) & backend parser (backbone_screen.py)
    toks, errs = parsing.parse_backbone_mutations("a-2v, e15ak ; g16a")
    assert not errs and parsing.format_backbone_mutations(toks) == "A-2V:E15AK:G16A"
    assert [t["pos_key"] for t in toks] == [(-2, ""), (15, "A"), (16, "")]

    _, err_syn = parsing.parse_backbone_mutations("A-2A")
    assert err_syn and "Synonymous" in err_syn[0]
    _, err_dup = parsing.parse_backbone_mutations("A-2V:A-2I")
    assert err_dup and "Duplicate" in err_dup[0]
    _, err_bad = parsing.parse_backbone_mutations("NOTAMUT")
    assert err_bad
    _, err_nonstd = parsing.parse_backbone_mutations("X12A")
    assert err_nonstd

    # 2. Resolution against sequence & PDB numbering + Mode 1/2 DataFrame construction
    wt_seq = "ALVEGW"
    seq_to_pdb = {1: "-2", 2: "14", 3: "15", 4: "15A", 5: "16", 6: "17"}
    pdb_to_seq = {v: k for k, v in seq_to_pdb.items()}
    dist_mat = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]).astype(float) * 2.5

    resolved = bb_mod.resolve_backbone_mutations("E15AK, A-2V", wt_seq, seq_to_pdb, pdb_to_seq, chain="A")
    assert resolved.pdb_str == "A-2V:E15AK"
    assert resolved.seq_str == "A1V:E4K"
    assert resolved.seq_positions == frozenset({1, 4})
    assert resolved.pdb_positions == frozenset({"-2", "15A"})
    assert bb_mod.apply_backbone_to_seq(wt_seq, resolved) == "VLVKGW"

    with pytest.raises(ValueError, match="not found"):
        bb_mod.resolve_backbone_mutations("A99V", wt_seq, seq_to_pdb, pdb_to_seq, chain="A")
    with pytest.raises(ValueError, match="mismatches"):
        bb_mod.resolve_backbone_mutations("G-2V", wt_seq, seq_to_pdb, pdb_to_seq, chain="A")

    # Mode 1 singles in Mutated-bg mode automatically locks/excludes fixed positions (-2, 15A)
    df_bg = bb_mod.build_backbone_screening_df(
        wt_seq=wt_seq, seq_to_pdb=seq_to_pdb, pdb_to_seq=pdb_to_seq,
        resolved_bb=resolved, backbone_ref="background",
        pdb_file=str(fx["pdb"]), code="edge", chain="A", mode="singles",
    )
    assert len(df_bg) == 4 * 19  # 4 remaining positions (14, 15, 16, 17)
    bg_pos_keys = {parsing.parse_mut_string(m)[0]["pos_key"] for m in df_bg["mut_type_pdb"]}
    assert bg_pos_keys == {(14, ""), (15, ""), (16, ""), (17, "")}

    # Mode 1 singles in Original-WT compound mode prepends fixed mutations sorted by seq index
    df_wt = bb_mod.build_backbone_screening_df(
        wt_seq=wt_seq, seq_to_pdb=seq_to_pdb, pdb_to_seq=pdb_to_seq,
        resolved_bb=resolved, backbone_ref="wt",
        pdb_file=str(fx["pdb"]), code="edge", chain="A", mode="singles",
    )
    assert len(df_wt) == 4 * 19
    assert all(m.startswith("A-2V:") and ":E15AK" in m and len(m.split(":")) == 3 for m in df_wt["mut_type_pdb"])
    assert "A-2V:L14I:E15AK" in set(df_wt["mut_type_pdb"])
    assert "A-2V:E15AK:W17F" in set(df_wt["mut_type_pdb"])

    # If --screen_residues selects ONLY locked backbone positions -> error
    with pytest.raises(ValueError, match="No screenable non-fixed"):
        bb_mod.build_backbone_screening_df(
            wt_seq=wt_seq, seq_to_pdb=seq_to_pdb, pdb_to_seq=pdb_to_seq,
            resolved_bb=resolved, backbone_ref="background",
            pdb_file=str(fx["pdb"]), code="edge", chain="A", mode="singles",
            screen_residues="-2,15A",
        )

    # Mode 2 Direct Mutations rejects overlap with locked position, accepts non-overlapping
    with pytest.raises(ValueError, match="fixed backbone position"):
        bb_mod.build_backbone_screening_df(
            wt_seq=wt_seq, seq_to_pdb=seq_to_pdb, pdb_to_seq=pdb_to_seq,
            resolved_bb=resolved, backbone_ref="wt",
            pdb_file=str(fx["pdb"]), code="edge", chain="A", mutations="L14I,A-2I:V15I",
        )
    df_dir_wt = bb_mod.build_backbone_screening_df(
        wt_seq=wt_seq, seq_to_pdb=seq_to_pdb, pdb_to_seq=pdb_to_seq,
        resolved_bb=resolved, backbone_ref="wt",
        pdb_file=str(fx["pdb"]), code="edge", chain="A", mutations="L14I,V15I:W17F",
    )
    assert list(df_dir_wt["mut_type_pdb"]) == ["A-2V:L14I:E15AK", "A-2V:V15I:E15AK:W17F"]

    # 3. Mocked backbone_screen.main() for BOTH background and wt modes
    fake_repo = tmp_path / "fake_repo_bb"
    (fake_repo / "src" / "esm_msr").mkdir(parents=True)
    (fake_repo / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")

    seen_cmds = []

    def _fake_bb_subproc(cmd, cwd, env, label):
        seen_cmds.append(list(cmd))
        in_csv = cmd[cmd.index("--input_csv") + 1]
        out_csv = cmd[cmd.index("--output_csv") + 1]
        in_df = pd.read_csv(in_csv, dtype={"chain": str})
        skip_rev = "--skip_reverse" in cmd
        out_rows = []
        for idx_r, row in in_df.iterrows():
            wt_s = 0.5 + 0.01 * idx_r
            rec = {
                "pdb_file": row["pdb_file"],
                "code": row["code"],
                "chain": row["chain"],
                "mut_type_renumbered": row["mut_type_renumbered"],
                "mut_type_pdb": row["mut_type_pdb"],
                "wt_lora_pred": wt_s,
            }
            if not skip_rev:
                n_m = len(str(row["mut_type_pdb"]).split(":"))
                epi_v = 0.0 if n_m == 1 else 0.30
                rec["mt_lora_pred"] = wt_s + 2.0 * epi_v
                rec["combined_pred"] = wt_s + epi_v
                rec["epi_pred"] = epi_v
            out_rows.append(rec)
        pd.DataFrame(out_rows).to_csv(out_csv, index=False)

    with (
        patch.object(
            bb_mod,
            "_prepare_structure_and_mapping",
            return_value=(str(fx["pdb"]), "A", wt_seq, seq_to_pdb, pdb_to_seq, dist_mat),
        ),
        patch.object(bb_mod, "_run_subprocess_streaming", side_effect=_fake_bb_subproc),
    ):
        out_bg_csv = tmp_path / "bb_mode1_bg.csv"
        rc_bg = bb_mod.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--output_csv", str(out_bg_csv), "--backbone_mutation", "A-2V", "--backbone_ref", "background",
            "--mode", "singles", "--skip_reverse", "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc_bg == 0 and out_bg_csv.is_file()
        assert "--backbone_mutation" in seen_cmds[-1]
        assert seen_cmds[-1][seen_cmds[-1].index("--backbone_mutation") + 1] == "A1V"
        df_out_bg = pd.read_csv(out_bg_csv)
        assert len(df_out_bg) == 5 * 19
        assert set(df_out_bg["backbone_mutation"]) == {"A-2V"}
        assert set(df_out_bg["backbone_ref"]) == {"background"}

        out_wt_csv = tmp_path / "bb_mode1_wt.csv"
        rc_wt = bb_mod.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--output_csv", str(out_wt_csv), "--backbone_mutation", "A-2C", "--backbone_ref", "wt",
            "--mode", "singles", "--calculate_distances", "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc_wt == 0 and out_wt_csv.is_file()
        assert "--backbone_mutation" not in seen_cmds[-1]
        assert "--skip_additive" in seen_cmds[-1]
        df_out_wt = pd.read_csv(out_wt_csv)
        assert len(df_out_wt) == 5 * 19
        assert all(m.startswith("A-2C:") and len(m.split(":")) == 2 for m in df_out_wt["mut_type_pdb"])
        assert set(df_out_wt["backbone_mutation"]) == {"A-2C"}
        assert set(df_out_wt["backbone_ref"]) == {"wt"}

    # 4. Tab 2 CSV parsing + projected singles + Cys/Pro filter + Top-M disjointness + 2D Heatmap on wt compound CSV!
    parsed_wt = parsing.parse_esm_msr_csv(
        str(out_wt_csv),
        requested_score_col="combined_pred",
        target_chain="A",
        exclude_mt_aa={"C"},  # Must NOT drop rows because fixed backbone A-2C has mut='C'!
    )
    assert parsed_wt.ok, parsed_wt.error
    assert parsed_wt.backbone_mutation == "A-2C" and parsed_wt.backbone_ref == "wt"
    assert parsed_wt.backbone_positions == ((-2, ""),)
    assert parsed_wt.singles_projected_from_compound is True
    # 5 non-fixed positions x 18 non-Cys mutant AAs = 90 projected singles (pos -2 excluded)
    assert parsed_wt.n_singles == 5 * 18 and parsed_wt.n_positions == 5
    assert parsed_wt.n_multis == 5 * 18 and len(parsed_wt.epistasis_rows) == 5 * 18

    # select_top_m_pairs with diverse_positions=True excludes fixed pos -2 -> returns all 5 disjoint additional sites!
    top_wt_pairs = parsing.select_top_m_pairs(parsed_wt, top_m=5, sort_by="combined_pred", diverse_positions=True)
    assert len(top_wt_pairs) == 5
    assert all(p.pos1 == (-2, "") for p in top_wt_pairs)
    assert len({p.pos2 for p in top_wt_pairs}) == 5

    # Export 2D heatmap directly from projected compound-WT singles
    wt_hm = tmp_path / "wt_compound_hm.png"
    heatmap.export_mutational_heatmap(parsed_wt, str(wt_hm), dpi=120)
    assert wt_hm.is_file() and np.array(Image.open(wt_hm)).shape[1] > 400

    # 5. Mocked fast_doubles.main() with --backbone_mutation in BOTH background and wt modes
    fd_cmds = []

    def _fake_fd_stage(cmd, cwd, env, stage_label):
        fd_cmds.append(list(cmd))
        in_csv = cmd[cmd.index("--input_csv") + 1]
        out_csv = cmd[cmd.index("--output_csv") + 1]
        in_df = pd.read_csv(in_csv, dtype={"chain": str})
        skip_rev = "--skip_reverse" in cmd
        rows = []
        for idx_r, row in in_df.iterrows():
            m_ren = str(row["mut_type_renumbered"])
            # Deterministic score: backbone A1V gets +1.50; each additional token gets +0.10..+0.90
            parts = m_ren.split(":")
            wt_s = sum(1.50 if p == "A1V" else (0.2 + 0.03 * int(p[1:-1]) + 0.01 * (ord(p[-1]) - 65)) for p in parts)
            rec = {
                "pdb_file": row["pdb_file"],
                "code": row["code"],
                "chain": row["chain"],
                "mut_type_renumbered": m_ren,
                "mut_type_pdb": row["mut_type_pdb"],
                "wt_lora_pred": wt_s,
            }
            if not skip_rev:
                rec["mt_lora_pred"] = wt_s + 0.60
                rec["combined_pred"] = wt_s + 0.30
                rec["epi_pred"] = 0.30
            rows.append(rec)
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    with (
        patch.dict(sys.modules, {"backbone_screen": bb_mod}),
        patch.object(
            bb_mod,
            "_prepare_structure_and_mapping",
            return_value=(str(fx["pdb"]), "A", wt_seq, seq_to_pdb, pdb_to_seq, dist_mat),
        ),
        patch.object(fast_doubles, "_run_inference_stage", side_effect=_fake_fd_stage),
    ):
        # (a) Mutated-bg fast doubles: both Stage 1 & Stage 2 pass --backbone_mutation A1V
        out_fd_bg = tmp_path / "fd_bg.csv"
        fd_cmds.clear()
        rc_fdb = fast_doubles.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--output_csv", str(out_fd_bg), "--top_n", "10", "--order", "2",
            "--backbone_mutation", "A-2V", "--backbone_ref", "background",
            "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc_fdb == 0 and len(fd_cmds) == 2
        assert "--backbone_mutation" in fd_cmds[0] and "--backbone_mutation" in fd_cmds[1]
        df_fdb = pd.read_csv(out_fd_bg)
        assert set(df_fdb["backbone_mutation"]) == {"A-2V"} and set(df_fdb["backbone_ref"]) == {"background"}
        assert not df_fdb["mut_type_pdb"].str.contains("-2").any()

        # (b) Original-WT compound fast doubles: Stage 2 rescores compound triples A-2V:m1:m2 with bb_wt_score shifted!
        out_fd_wt = tmp_path / "fd_wt.csv"
        fd_cmds.clear()
        rc_fdw = fast_doubles.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--output_csv", str(out_fd_wt), "--top_n", "8", "--order", "2",
            "--backbone_mutation", "A-2V", "--backbone_ref", "wt",
            "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc_fdw == 0 and len(fd_cmds) == 2
        assert "--backbone_mutation" not in fd_cmds[0] and "--backbone_mutation" not in fd_cmds[1]
        df_fdw = pd.read_csv(out_fd_wt)
        assert set(df_fdw["backbone_mutation"]) == {"A-2V"} and set(df_fdw["backbone_ref"]) == {"wt"}
        # All rows include A-2V: Stage-1 singles are 2-mut (A-2V:m), Stage-2 doubles are 3-mut (A-2V:m1:m2)!
        assert all(m.startswith("A-2V:") for m in df_fdw["mut_type_pdb"])
        s2_rows = df_fdw[df_fdw["full_rank"].notna()]
        assert len(s2_rows) == 8
        assert all(len(m.split(":")) == 3 for m in s2_rows["mut_type_pdb"])
        # stage1_additive_pred includes bb_wt_score (+1.50), matching Stage-2 wt_lora_pred exactly!
        assert np.allclose(s2_rows["stage1_additive_pred"], s2_rows["wt_lora_pred"], atol=1e-6)
        assert s2_rows["dist"].notna().all()
        parsed_fdw = parsing.parse_esm_msr_csv(str(out_fd_wt), requested_score_col="combined_pred", target_chain="A")
        assert parsed_fdw.ok and parsed_fdw.singles_projected_from_compound is True
        assert parsed_fdw.n_singles == 5 * 19 and parsed_fdw.n_multis == 8

    # 6. Mocked combinatorial_screen.main() with --backbone_mutation (overlap rejection, background, and wt MCMC E(B)!)
    resolved_single = bb_mod.resolve_backbone_mutations("A-2V", wt_seq, seq_to_pdb, pdb_to_seq, chain="A")

    def _mock_comb_score(muts_list, *, skip_reverse=False, quiet=True):
        out = []
        for muts in muts_list:
            wt_s = sum(3.50 if (w, p, m) == ("A", 1, "V") else (0.15 * p + 0.02 * (ord(m) - 65)) for w, p, m in muts)
            epi_s = 0.0 if len(muts) == 1 else 0.25
            out.append({
                "wt_lora_pred": wt_s,
                "mt_lora_pred": float("nan") if skip_reverse else (wt_s + 2.0 * epi_s),
                "combined_pred": float("nan") if skip_reverse else (wt_s + epi_s),
                "epi_pred": float("nan") if skip_reverse else epi_s,
            })
        return out

    mock_comb_ctx = {
        "wt_seq": wt_seq,
        "seq_to_pdb": seq_to_pdb,
        "pdb_to_seq": pdb_to_seq,
        "dist_matrix": dist_mat,
        "has_wt_cache": True,
        "score_mut_tuples": _mock_comb_score,
        "resolved_bb": resolved_single,
    }
    with (
        patch.object(comb, "_prepare_stage_structure", return_value=(str(fx["pdb"]), "A")),
        patch.object(comb, "_load_model_and_scorer", return_value=mock_comb_ctx),
    ):
        # Overlap between --positions and fixed backbone pos -2 is rejected!
        with pytest.raises(RuntimeError, match="overlap fixed backbone"):
            comb.main([
                "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
                "--positions=-2,14", "--strategy", "deterministic",
                "--backbone_mutation", "A-2V", "--backbone_ref", "background",
                "--output_csv", str(tmp_path / "comb_overlap.csv"),
                "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
            ])

        # Original-WT compound MCMC: verifies compound outputs, metadata, and exact E(B) base energy
        out_cm_wt = tmp_path / "comb_mcmc_wt.csv"
        rc_cm = comb.main([
            "--repo_dir", str(fake_repo), "--pdb_file", str(fx["pdb"]), "--code", "edge", "--chain", "A",
            "--positions", "14,15A", "--strategy", "mcmc", "--temperature", "0.5",
            "--mcmc_steps", "12", "--mcmc_chains", "4", "--seed", "7",
            "--backbone_mutation", "A-2V", "--backbone_ref", "wt",
            "--output_csv", str(out_cm_wt), "--zero_shot", "--device", "cpu", "--model_dtype", "float32",
        ])
        assert rc_cm == 0 and out_cm_wt.is_file()
        df_cm = pd.read_csv(out_cm_wt)
        assert set(df_cm["backbone_mutation"]) == {"A-2V"} and set(df_cm["backbone_ref"]) == {"wt"}
        assert all(m.startswith("A-2V:") for m in df_cm["mut_type_pdb"])
        assert (df_cm["n_mut"] >= 2).all()
        parsed_cm = parsing.parse_esm_msr_csv(str(out_cm_wt), requested_score_col="combined_pred", target_chain="A")
        assert parsed_cm.ok and parsed_cm.singles_projected_from_compound is True
        assert parsed_cm.n_singles == 38  # 2 positions x 19 singles projected cleanly!

    # Direct MCMC detailed balance verification with non-zero wt_record (E(B) = +3.5)!
    toy_sites = [
        comb.SiteSpec(seq_pos=2, pdb_label="14", wt_aa="L", mut_aas=("I", "V")),
    ]
    toy_e = {("L",): 3.5, ("I",): 4.2, ("V",): 3.0}
    res_wt_rec = comb.run_combinatorial_mcmc(
        toy_sites,
        lambda sts: [{"wt_lora_pred": toy_e[s], "mt_lora_pred": toy_e[s], "combined_pred": toy_e[s], "epi_pred": 0.0} for s in sts],
        temperature=1.0, steps=3000, n_chains=4, seed=13,
        wt_record={"wt_lora_pred": 3.5, "mt_lora_pred": 3.5, "combined_pred": 3.5, "epi_pred": 0.0},
    )
    tot_v = res_wt_rec["visit_counts"].get(("I",), 0) + res_wt_rec["visit_counts"].get(("V",), 0)
    p_i_emp = res_wt_rec["visit_counts"].get(("I",), 0) / tot_v
    p_i_exact = math.exp(4.2) / (math.exp(4.2) + math.exp(3.0))
    assert abs(p_i_emp - p_i_exact) < 0.04, f"MCMC wt_record drift: emp={p_i_emp:.4f} vs exact={p_i_exact:.4f}"


def test_heatmap_pair_card_palettes_and_env_discovery(tmp_path):
    from PIL import Image

    parsing, _, heatmap = _load_pure_modules()
    fx = generate_synthetic_fixtures(tmp_path)

    # 1. All 5 COLOR_PALETTES use zero-network ChimeraX specs (explicit hex/color stops)
    assert parsing.DEFAULT_PALETTE_KEY == "purple_white_green"
    assert parsing.get_color_palette()["key"] == "purple_white_green"
    assert parsing.get_color_palette("nonexistent_palette")["key"] == "purple_white_green"
    assert list(parsing.COLOR_PALETTES.keys()) == [
        "purple_white_green",
        "blue_white_red",
        "brown_white_teal",
        "viridis",
        "cividis",
    ]
    for key, spec in parsing.COLOR_PALETTES.items():
        assert ":" in spec["chimerax"], f"Palette {key} should use colon-delimited stops: {spec}"
        assert parsing.get_color_palette(key)["key"] == key
        assert parsing.get_color_palette(spec["mpl"])["key"] == key

    # 2. Heatmap export (PNG, PDF, SVG + custom vmin/vmax + unified 2-stage CSV)
    parsed = parsing.parse_esm_msr_csv(str(fx["two_stage"]), requested_score_col="combined_pred", target_chain="A")
    assert parsed.ok
    for ext, pal_key in [("png", "purple_white_green"), ("pdf", "viridis"), ("svg", "brown_white_teal")]:
        out_hm = tmp_path / f"hm_{pal_key}.{ext}"
        res_path = heatmap.export_mutational_heatmap(
            parsed, str(out_hm), palette_key=pal_key, vmin=-2.0, vmax=2.0, dpi=120
        )
        assert Path(res_path).is_file() and Path(res_path).stat().st_size > 1000
    arr = np.array(Image.open(tmp_path / "hm_purple_white_green.png"))
    assert arr.shape[0] > 200 and arr.shape[1] > 400
    assert len(np.unique(arr.reshape(-1, arr.shape[-1]), axis=0)) > 40

    # 3. Pair legend card export
    pairs = parsing.select_top_m_pairs(parsed, top_m=5, sort_by="combined_pred", diverse_positions=True)
    out_card = tmp_path / "pair_card.png"
    card_path = heatmap.export_pair_legend_card(pairs, str(out_card), dpi=120)
    assert Path(card_path).is_file() and Path(card_path).stat().st_size > 1000
    carr = np.array(Image.open(out_card))
    assert len(np.unique(carr.reshape(-1, carr.shape[-1]), axis=0)) > 20

    # 4. discover_python_environments with synthetic conda/venv dirs (incl. editable .pth esm_msr)
    fake_home = tmp_path / "fake_home"
    env_plain = fake_home / "miniconda3" / "envs" / "plain_env"
    env_torch = fake_home / "miniconda3" / "envs" / "torch_env"
    env_msr = fake_home / "miniconda3" / "envs" / "msr_top_env"
    for ed in (env_plain, env_torch, env_msr):
        (ed / "bin").mkdir(parents=True)
        (ed / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
        (ed / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
    (env_torch / "lib" / "python3.11" / "site-packages" / "torch").mkdir()
    (env_msr / "lib" / "python3.11" / "site-packages" / "torch").mkdir()
    (env_msr / "lib" / "python3.11" / "site-packages" / "esm").mkdir()
    (env_msr / "lib" / "python3.11" / "site-packages" / "__editable__.esm_msr-0.3.0.pth").write_text("/tmp\n")

    with patch.dict(os.environ, {"HOME": str(fake_home)}, clear=False):
        os.environ.pop("CONDA_PREFIX", None)
        os.environ.pop("VIRTUAL_ENV", None)
        found = parsing.discover_python_environments(base_repo_path=None)
    names = [e.name for e in found]
    assert names[:2] == ["msr_top_env", "torch_env"], f"Unexpected ranking: {names}"
    assert found[0].has_esm_msr and found[0].has_esm and found[0].has_torch


def test_backbone_hparams_cache_detection_and_hf_catalog_helpers(tmp_path):
    import json

    parsing, _, _ = _load_pure_modules()

    # 1. read_hparams_backbone for YAML (explicit, alias, missing -> default) and JSON
    yaml_600 = tmp_path / "hp_600.yaml"
    yaml_600.write_text("backbone: esmc-600m\nlora_alpha_wt: 4\n", encoding="utf-8")
    assert parsing.read_hparams_backbone(config_path=str(yaml_600)) == "esmc_600m"

    sub_6b = tmp_path / "esmc6b_ckpt"
    sub_6b.mkdir()
    (sub_6b / "hparams.yaml").write_text("backbone: 'biohub/esmc-6b-2024-12'\n", encoding="utf-8")
    fake_ckpt = sub_6b / "lora_seed1.safetensors"
    fake_ckpt.write_bytes(b"stub")
    assert parsing.read_hparams_backbone(checkpoint_path=str(fake_ckpt)) == "esmc_6b"

    json_cfg = tmp_path / "cfg.json"
    json_cfg.write_text(json.dumps({"backbone": "esmc_600m"}), encoding="utf-8")
    assert parsing.read_hparams_backbone(config_path=str(json_cfg)) == "esmc_600m"
    assert parsing.read_hparams_backbone(config_path="", checkpoint_path="") == "esm3_sm_open_v0"
    assert parsing.is_esmc_backbone_name("esmc_600m") and parsing.is_esmc_backbone_name("esmc_6b")
    assert not parsing.is_esmc_backbone_name("esm3_sm_open_v0")

    # 2. detect_local_base_model_cache (ESM3, ESMC-600M, ESMC-6B remapped + sharded)
    fake_home = tmp_path / "home"
    fake_hub = tmp_path / "hub"
    with patch.dict(os.environ, {"HOME": str(fake_home), "HF_HUB_CACHE": str(fake_hub)}, clear=False):
        os.environ.pop("HF_HOME", None)
        os.environ.pop("ESMC6B_DIR", None)
        assert parsing.detect_local_base_model_cache("esm3_sm_open_v0") == (False, "")
        assert parsing.detect_local_base_model_cache("esmc_600m") == (False, "")
        assert parsing.detect_local_base_model_cache("esmc_6b") == (False, "")

        # ESMC-600M cached in HF hub
        snap600 = fake_hub / "models--EvolutionaryScale--esmc-600m-2024-12" / "snapshots" / "abc"
        (snap600 / "data" / "weights").mkdir(parents=True)
        (snap600 / "data" / "weights" / "esmc_600m_2024_12_v0.pth").write_bytes(b"600")
        ok600, p600 = parsing.detect_local_base_model_cache("esmc_600m")
        assert ok600 and Path(p600).resolve() == snap600.resolve()

        # ESMC-6B sharded incomplete -> False, complete -> True
        snap6b = fake_hub / "models--biohub--esmc-6b-2024-12" / "snapshots" / "def"
        snap6b.mkdir(parents=True)
        (snap6b / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w0": "s1.safetensors", "w1": "s2.safetensors"}}),
            encoding="utf-8",
        )
        (snap6b / "s1.safetensors").write_bytes(b"1")
        assert parsing.detect_local_base_model_cache("esmc_6b")[0] is False
        (snap6b / "s2.safetensors").write_bytes(b"2")
        ok6b, p6b = parsing.detect_local_base_model_cache("esmc_6b")
        assert ok6b and Path(p6b).resolve() == snap6b.resolve()

        # ESMC-6B remapped override
        remapped = tmp_path / "remapped_6b"
        remapped.mkdir()
        (remapped / "esmc_6b_bf16_remapped.safetensors").write_bytes(b"bf16")
        ok_rem, p_rem = parsing.detect_local_base_model_cache("esmc_6b", base_model_loc=str(remapped))
        assert ok_rem and Path(p_rem).resolve() == remapped.resolve()

    # 3. group_hf_lora_files & parse_download_done_line
    groups = parsing.group_hf_lora_files(
        ["hparams.yaml", "lora_seed2.safetensors", "lora_seed1.safetensors", "splits/foo.pkl", "esmc_600m/lora_seed1.safetensors"],
        repo_id="sareeves96/esm-msr",
    )
    assert [g["subfolder"] for g in groups] == ["", "esmc_600m"]
    assert groups[0]["seeds"] == ["lora_seed1.safetensors", "lora_seed2.safetensors"]

    parsed_done = parsing.parse_download_done_line('[DOWNLOAD_DONE] {"kind": "base", "backbone": "esmc_6b", "path": "/tmp/x"}')
    assert parsed_done == {"kind": "base", "backbone": "esmc_6b", "path": "/tmp/x"}
    assert parsing.parse_download_done_line("ordinary log line") is None


def test_model_cache_worker_protocol_session_and_runners(tmp_path):
    """Test persistent model_worker protocol, cache keys, CPU offload, struct/WT LRU, and all 4 runners."""
    import io
    import json
    import types
    import pandas as pd

    parsing = _load_submodule("parsing")
    mw = _load_submodule("model_worker")
    bb_mod = _load_submodule("backbone_screen")
    fd_mod = _load_submodule("fast_doubles")
    comb_mod = _load_submodule("combinatorial_screen")

    # 1. Worker event line parser
    ev = parsing.parse_worker_event_line('[ESM_MSR_WORKER_EVENT] {"event":"ready","pid":1234}')
    assert ev == {"event": "ready", "pid": 1234}
    assert parsing.parse_worker_event_line("plain log line") is None
    assert parsing.parse_worker_event_line("[ESM_MSR_WORKER_EVENT] {not json") is None

    # 2. Strict model cache key invariants (including on-disk file mtime/size fingerprinting)
    ckpt_a = tmp_path / "lora_seed1.safetensors"
    hp_a = tmp_path / "hparams.yaml"
    ckpt_a.write_bytes(b"ckpt-v1")
    hp_a.write_text("backbone: esm3_sm_open_v0\nlora_alpha_wt: 4\nlora_alpha_mt: 16\n", encoding="utf-8")

    base_kw = dict(
        eff_backbone="esm3_sm_open_v0",
        resolved_ckpt=str(ckpt_a),
        resolved_cfg=str(hp_a),
        cfg_inline_hash=None,
        resolved_base_loc=None,
        zero_shot=False,
        device="cuda",
        model_dtype="bfloat16",
        eff_sigma=1.0,
        lora_alpha_wt=4.0,
        lora_alpha_mt=16.0,
        eff_plddt_mode="zero",
        eff_disable_calibration=False,
        cal_scale_wt=None,
        cal_bias_wt=None,
        cal_scale_mt=None,
        cal_bias_mt=None,
    )
    k1 = mw.build_model_cache_key(**base_kw)
    k2 = mw.build_model_cache_key(**base_kw)
    assert k1 == k2
    assert mw.build_model_cache_key(**{**base_kw, "eff_sigma": 0.5}) != k1
    assert mw.build_model_cache_key(**{**base_kw, "device": "cpu"}) != k1
    assert mw.build_model_cache_key(**{**base_kw, "model_dtype": "float32"}) != k1
    assert mw.build_model_cache_key(**{**base_kw, "eff_disable_calibration": True}) != k1
    assert mw.build_model_cache_key(**{**base_kw, "cal_scale_wt": 0.5}) != k1
    # Modifying checkpoint file bytes on disk invalidates key via size/mtime fingerprint
    ckpt_a.write_bytes(b"ckpt-v2-different-size")
    assert mw.build_model_cache_key(**base_kw) != k1

    # 3. Lightweight fake torch + esm_msr modules to test ModelCacheSession end-to-end without GPU
    class _FakeTensor:
        def __init__(self, data, device="cpu"):
            self._arr = np.asarray(data)
            self.device = device
            self.shape = self._arr.shape

        def detach(self):
            return self

        def cpu(self):
            return _FakeTensor(self._arr.copy(), device="cpu")

        def float(self):
            return _FakeTensor(self._arr.astype(np.float32), device=self.device)

        def to(self, dev):
            return _FakeTensor(self._arr.copy(), device=str(dev))

        def clone(self):
            return _FakeTensor(self._arr.copy(), device=self.device)

        def numpy(self):
            return self._arr.copy()

        def tolist(self):
            return self._arr.tolist()

    class _FakeDevice:
        def __init__(self, spec):
            s = str(spec)
            self.raw = s
            self.type = s.split(":", 1)[0]

        def __str__(self):
            return self.raw

    cuda_empty_calls = []

    class _FakeNoGrad:
        def __call__(self, fn=None):
            return fn if fn is not None else self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.device = _FakeDevice
    fake_torch.no_grad = _FakeNoGrad
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: cuda_empty_calls.append(1),
    )
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))

    model_init_calls = []
    preprocess_calls = []
    wt_forward_calls = []

    class _FakeMSRModel:
        def __init__(self, **kwargs):
            model_init_calls.append(dict(kwargs))
            self.device = "cpu"
            self.dtype = kwargs.get("model_dtype", "float32")
            self.mask_native_cond_struct = False
            self.to_history = []
            self.vocab = {aa: idx + 1 for idx, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}

        def load_lora_weights(self, checkpoint_path=None, load_wt_only=False):
            self.loaded_ckpt = checkpoint_path

        def apply_calibration_overrides(self, **kwargs):
            self.cal_overrides = kwargs

        def to(self, dev):
            self.device = str(dev)
            self.to_history.append(self.device)
            return self

        def eval(self):
            return self

        def _get_esm3_outputs(self, seq_toks, coords, struct_toks, plddt, active_model=None):
            wt_forward_calls.append((seq_toks.shape, active_model))
            return types.SimpleNamespace(
                sequence_logits=_FakeTensor(np.zeros((1, 8, 24), dtype=np.float32), device=self.device),
                embeddings=_FakeTensor(np.zeros((1, 8, 4), dtype=np.float32), device=self.device),
            )

        def _logits_from_esm3_output(self, out, pass_type):
            return out.sequence_logits

        def score_screening_batch(self, *, mut_pos, skip_reverse=False, cached_wt_esm3=None, **kwargs):
            n = int(mut_pos.shape[0])
            wt = _FakeTensor(np.full((n,), 0.4, dtype=np.float32), device=self.device)
            mt = _FakeTensor(np.full((n,), np.nan if skip_reverse else 0.8, dtype=np.float32), device=self.device)
            comb = _FakeTensor(np.full((n,), np.nan if skip_reverse else 0.6, dtype=np.float32), device=self.device)
            return {"wt_lora_pred": wt, "mt_lora_pred": mt, "combined_pred": comb}

    def _fake_preprocess_structure(model, pdb_path, chain, dev, backbone_mutation, assert_wt=False, assert_mut=False, mask_ctx=False, mask_struct_only=False):
        preprocess_calls.append((pdb_path, chain, backbone_mutation))
        return (
            _FakeTensor([[1, 2, 3, 4, 5, 6]], device=str(dev)),
            _FakeTensor(np.zeros((1, 6, 37, 3), dtype=np.float32), device=str(dev)),
            _FakeTensor(np.ones((1, 6), dtype=np.float32), device=str(dev)),
            _FakeTensor(np.zeros((1, 6), dtype=np.int64), device=str(dev)),
            "ALVEGW",
        )

    def _fake_infer_mutants(model, df, batch_size=16, device=None, backbone_mutation=None, optimize_wt_pass=True, quiet=False, skip_additive=True, skip_reverse=False, mask_strategy=None, calculate_distances=False, gate_singles_epistasis=False):
        inf_m = sys.modules["esm_msr.inference"]
        seq_t, coords_t, plddt_t, struct_t, _wt_s = inf_m.preprocess_structure(
            model, df["pdb_file"].iloc[0], df["chain"].iloc[0], device, backbone_mutation, assert_wt=True
        )
        wt_mask = mask_strategy.get("wt") if isinstance(mask_strategy, dict) else mask_strategy
        if optimize_wt_pass and wt_mask is None:
            out = model._get_esm3_outputs(seq_t, coords_t, struct_t, plddt_t)
            _ = model._logits_from_esm3_output(out, "wt")
        rows = []
        for row in df.itertuples(index=False):
            n_m = len(str(row.mut_type_pdb).split(":"))
            rows.append(
                {
                    "pdb_file": row.pdb_file,
                    "code": row.code,
                    "chain": row.chain,
                    "mut_type_renumbered": row.mut_type_renumbered,
                    "mut_type_pdb": row.mut_type_pdb,
                    "wt_lora_pred": 0.4 * n_m,
                    "mt_lora_pred": np.nan if skip_reverse else (0.8 * n_m),
                    "combined_pred": np.nan if skip_reverse else (0.6 * n_m),
                    "epi_pred": np.nan if skip_reverse else (0.0 if n_m == 1 else 0.2),
                    **({"dist": 4.5} if (calculate_distances and n_m == 2) else {}),
                }
            )
        return pd.DataFrame(rows).dropna(how="all", axis=1)

    fake_esm_msr = types.ModuleType("esm_msr")
    fake_cfg = types.ModuleType("esm_msr.config")
    fake_cfg.DEFAULT_BACKBONE = "esm3_sm_open_v0"
    fake_cfg.is_esmc_backbone = lambda bb: str(bb).startswith("esmc_")
    fake_cfg.resolve_backbone = lambda bb: str(bb or "esm3_sm_open_v0")

    fake_dl = types.ModuleType("esm_msr.downloads")
    fake_dl.resolve_checkpoint_spec = lambda spec: str(ckpt_a)

    fake_models = types.ModuleType("esm_msr.models")
    fake_models.MSRModel = _FakeMSRModel

    fake_pre = types.ModuleType("esm_msr.preprocess")
    fake_pre.is_mmcif_path = lambda p: str(p).lower().endswith((".cif", ".mmcif"))
    fake_pre.convert_mmcif_to_pdb = lambda src, dst, target_chain="A": (dst, target_chain)
    fake_pre.fix_noncanonical_residues = lambda src, dst, verbose=False: None
    fake_pre.repair_pdb = lambda src, dst, chain_id="A": True
    fake_pre.renumber_pdb = lambda src, dst: None
    fake_pre.download_pdb = lambda *a, **k: {}
    fake_pre.standardize_input_df = lambda df, bb=None: df
    fake_pre.compute_pairwise_heavy_atom_dist_matrix = lambda coords: _FakeTensor(np.full((6, 6), 5.0, dtype=np.float32))
    fake_pre.get_pdb_to_seq_mapping = lambda pdb, ch, seq, chain_obj=None: (
        {1: "-2", 2: "14", 3: "15", 4: "15A", 5: "16", 6: "17"},
        {"-2": 1, "14": 2, "15": 3, "15A": 4, "16": 5, "17": 6},
    )

    def _fake_gen_screen_df(args):
        if args.mutations:
            muts = [m.strip() for m in str(args.mutations).split(",") if m.strip()]
        else:
            muts = ["A-2V", "L14I", "V15I", "E15AK", "G16A", "W17F"]
        p2s = {"-2": 1, "14": 2, "15": 3, "15A": 4, "16": 5, "17": 6}
        rows = []
        for m_s in muts:
            ren_parts = []
            for tok in m_s.split(":"):
                wt, pos, mt = tok[0], tok[1:-1], tok[-1]
                ren_parts.append(f"{wt}{p2s.get(pos, 1)}{mt}")
            rows.append(
                {
                    "pdb_file": args.pdb_file,
                    "code": args.code,
                    "chain": args.chain,
                    "mut_type_renumbered": ":".join(ren_parts),
                    "mut_type_pdb": m_s,
                }
            )
        return pd.DataFrame(rows)

    fake_pre.generate_screening_df = _fake_gen_screen_df

    fake_inf = types.ModuleType("esm_msr.inference")
    fake_inf.preprocess_structure = _fake_preprocess_structure
    fake_inf.infer_mutants = _fake_infer_mutants
    fake_inf._prepare_sparse_batch = lambda m, muts_list, dev: {"mut_pos": _FakeTensor(np.ones((len(muts_list), 1))), "wt_id": None, "mt_id": None, "mut_mask": None}
    fake_inf._dtype_autocast = lambda m, dev: _FakeNoGrad()
    fake_inf.apply_lora_alpha_overrides = lambda wt, mt, sigma=1.0, lora_alpha_wt=None, lora_alpha_mt=None: (
        wt.__setitem__("lora_alpha", float(lora_alpha_wt) if lora_alpha_wt is not None else float(wt.get("lora_alpha", 4)) * float(sigma)),
        mt.__setitem__("lora_alpha", float(lora_alpha_mt) if lora_alpha_mt is not None else float(mt.get("lora_alpha", 16)) * float(sigma)),
    )
    fake_inf.build_zeroshot_lora_config = lambda seed=42: {"wt_config": {"lora_alpha": 0.0}, "mt_config": {"lora_alpha": 0.0}}
    fake_inf.calibration_from_hparams = lambda hp: {"tie_mt_scale": False, "per_mutation_bias": True}
    fake_inf.configure_base_model_location = lambda loc, backbone=None: None
    fake_inf.parse_hparams_to_lora_config = lambda hp, sigma=1.0, lora_alpha_wt=None, lora_alpha_mt=None: {
        "wt_config": {"lora_alpha": 4.0 * sigma if lora_alpha_wt is None else float(lora_alpha_wt)},
        "mt_config": {"lora_alpha": 16.0 * sigma if lora_alpha_mt is None else float(lora_alpha_mt)},
        "backbone": "esm3_sm_open_v0",
        "calibration": {"tie_mt_scale": False, "per_mutation_bias": True},
        "mask_strategy": None,
    }
    fake_inf.plddt_mode_from_hparams = lambda hp: "zero"
    fake_inf.resolve_calibration = lambda cal, t=None, p=None: {"tie_mt_scale": False, "per_mutation_bias": True}
    fake_inf.resolve_effective_mask_strategy = lambda ckpt_m, mask_strategy=None, mask_strategy_wt=None, mask_strategy_mt=None, zero_shot=False: (
        "independent" if zero_shot else (None if mask_strategy in (None, "none") else mask_strategy)
    )
    fake_inf.resolve_plddt_mode = lambda plddt_mode="zero": str(plddt_mode)
    fake_inf.warn_sigma_zero_settings = lambda **kw: []

    class _FakeProteinChain:
        sequence = "ALVEGW"

        @classmethod
        def from_pdb(cls, pdb_path, chain):
            return cls()

        def to_structure_encoder_inputs(self):
            return (_FakeTensor(np.zeros((1, 6, 37, 3), dtype=np.float32)), None, None)

    fake_esm = types.ModuleType("esm")
    fake_esm_u = types.ModuleType("esm.utils")
    fake_esm_us = types.ModuleType("esm.utils.structure")
    fake_esm_pc = types.ModuleType("esm.utils.structure.protein_chain")
    fake_esm_pc.ProteinChain = _FakeProteinChain

    fx = generate_synthetic_fixtures(tmp_path / "fx")
    pdb_copy_2 = tmp_path / "different_temp_copy.pdb"
    shutil.copy2(fx["pdb"], pdb_copy_2)

    patched_mods = {
        "torch": fake_torch,
        "esm": fake_esm,
        "esm.utils": fake_esm_u,
        "esm.utils.structure": fake_esm_us,
        "esm.utils.structure.protein_chain": fake_esm_pc,
        "esm_msr": fake_esm_msr,
        "esm_msr.config": fake_cfg,
        "esm_msr.downloads": fake_dl,
        "esm_msr.models": fake_models,
        "esm_msr.preprocess": fake_pre,
        "esm_msr.inference": fake_inf,
        "backbone_screen": bb_mod,
        "fast_doubles": fd_mod,
        "combinatorial_screen": comb_mod,
    }

    with patch.dict(sys.modules, patched_mods):
        sess = mw.ModelCacheSession(repo_dir=str(_REPO_ROOT), emit_events=False)
        try:
            # Run 1: direct mutation A-2V on fx["pdb"] -> cold load (1 model load, 1 preprocess, 1 WT pass)
            out1 = tmp_path / "run1.csv"
            r1 = sess.run_job(
                "inference",
                [
                    "--pdb_file", str(fx["pdb"]),
                    "--code", "edge",
                    "--chain", "A",
                    "--mutations", "A-2V",
                    "--output_csv", str(out1),
                    "--checkpoint_path", str(ckpt_a),
                    "--device", "cuda",
                    "--model_dtype", "bfloat16",
                    "--sigma", "1.0",
                ],
                cwd=str(tmp_path),
            )
            assert r1["ok"] is True and r1["cache_hit"] is False
            assert out1.is_file()
            assert sess.stats["model_loads"] == 1
            assert len(preprocess_calls) == 1
            assert len(wt_forward_calls) == 1

            # Run 2: different mutation L14I on a DIFFERENT temp path with IDENTICAL PDB content ->
            # hits model cache, prep_pdb cache, struct cache, AND WT-pass cache!
            out2 = tmp_path / "run2.csv"
            r2 = sess.run_job(
                "inference",
                [
                    "--pdb_file", str(pdb_copy_2),
                    "--code", "edge",
                    "--chain", "A",
                    "--mutations", "L14I",
                    "--output_csv", str(out2),
                    "--checkpoint_path", str(ckpt_a),
                    "--device", "cuda",
                    "--model_dtype", "bfloat16",
                    "--sigma", "1.0",
                ],
                cwd=str(tmp_path),
            )
            assert r2["ok"] is True and r2["cache_hit"] is True
            assert sess.stats["model_loads"] == 1
            assert sess.stats["model_hits"] == 1
            assert sess.stats["prep_pdb_hits"] == 1
            assert sess.stats["struct_hits"] == 1
            assert sess.stats["wt_pass_hits"] == 1
            assert len(preprocess_calls) == 1
            assert len(wt_forward_calls) == 1

            # Offload to CPU RAM frees VRAM and subsequent run restores to CUDA without reloading from disk
            assert sess.offload_to_cpu() is True
            assert sess._offloaded is True
            assert sess._model.device == "cpu"
            assert len(cuda_empty_calls) >= 1

            # Run 3: Mode 1/2 backbone_screen reuses the SAME offloaded model (restores to cuda)
            out3 = tmp_path / "run3_bb.csv"
            r3 = sess.run_job(
                "backbone_screen",
                [
                    "--repo_dir", str(_REPO_ROOT),
                    "--pdb_file", str(fx["pdb"]),
                    "--code", "edge",
                    "--chain", "A",
                    "--output_csv", str(out3),
                    "--backbone_mutation", "A-2V",
                    "--backbone_ref", "background",
                    "--mutations", "L14I",
                    "--checkpoint_path", str(ckpt_a),
                    "--device", "cuda",
                    "--model_dtype", "bfloat16",
                    "--sigma", "1.0",
                ],
                cwd=str(tmp_path),
            )
            assert r3["ok"] is True and r3["cache_hit"] is True
            assert sess.stats["model_loads"] == 1
            assert sess.stats["ram_restores"] == 1
            assert sess._model.device == "cuda"
            df3 = pd.read_csv(out3)
            assert df3["backbone_mutation"].iloc[0] == "A-2V"

            # Run 4: Mode 3 fast_doubles executes BOTH Stage 1 & Stage 2 in-process on the SAME model!
            out4 = tmp_path / "run4_fd.csv"
            r4 = sess.run_job(
                "fast_doubles",
                [
                    "--repo_dir", str(_REPO_ROOT),
                    "--pdb_file", str(fx["pdb"]),
                    "--code", "edge",
                    "--chain", "A",
                    "--output_csv", str(out4),
                    "--top_n", "3",
                    "--order", "2",
                    "--checkpoint_path", str(ckpt_a),
                    "--device", "cuda",
                    "--model_dtype", "bfloat16",
                    "--sigma", "1.0",
                ],
                cwd=str(tmp_path),
            )
            assert r4["ok"] is True and r4["cache_hit"] is True
            assert sess.stats["model_loads"] == 1
            assert out4.is_file()

            # Run 5: Mode 4 combinatorial_screen reuses the SAME cached model via model_provider!
            out5 = tmp_path / "run5_comb.csv"
            r5 = sess.run_job(
                "combinatorial_screen",
                [
                    "--repo_dir", str(_REPO_ROOT),
                    "--pdb_file", str(fx["pdb"]),
                    "--code", "edge",
                    "--chain", "A",
                    "--positions", "14,15",
                    "--strategy", "mcmc",
                    "--mcmc_steps", "2",
                    "--mcmc_chains", "2",
                    "--output_csv", str(out5),
                    "--checkpoint_path", str(ckpt_a),
                    "--device", "cuda",
                    "--model_dtype", "bfloat16",
                    "--sigma", "1.0",
                ],
                cwd=str(tmp_path),
            )
            assert r5["ok"] is True and r5["cache_hit"] is True
            assert sess.stats["model_loads"] == 1
            assert out5.is_file()

            # Changing sigma invalidates model key -> clean reload (model_loads == 2)
            out6 = tmp_path / "run6_sig05.csv"
            r6 = sess.run_job(
                "inference",
                [
                    "--pdb_file", str(fx["pdb"]),
                    "--code", "edge",
                    "--chain", "A",
                    "--mutations", "A-2V",
                    "--output_csv", str(out6),
                    "--checkpoint_path", str(ckpt_a),
                    "--device", "cuda",
                    "--model_dtype", "bfloat16",
                    "--sigma", "0.5",
                ],
                cwd=str(tmp_path),
            )
            assert r6["ok"] is True and r6["cache_hit"] is False
            assert sess.stats["model_loads"] == 2

            # Manual unload clears model and caches
            assert sess.unload(reason="test") is True
            assert sess._model is None
            assert len(sess._struct_cache) == 0 and len(sess._wt_output_cache) == 0

            # serve_loop JSON-lines protocol (ready, ping->pong, invalid JSON, unknown cmd, shutdown)
            in_buf = io.StringIO(
                json.dumps({"cmd": "ping"}) + "\n"
                + "{bad json\n"
                + json.dumps({"cmd": "bogus_cmd"}) + "\n"
                + json.dumps({"cmd": "shutdown"}) + "\n"
            )
            out_buf = io.StringIO()
            with patch.object(sys, "stdout", out_buf):
                rc_srv = mw.serve_loop(str(_REPO_ROOT), in_stream=in_buf, session=sess)
            assert rc_srv == 0
            ev_lines = [
                parsing.parse_worker_event_line(ln.strip())
                for ln in out_buf.getvalue().splitlines()
                if parsing.parse_worker_event_line(ln.strip()) is not None
            ]
            ev_kinds = [e["event"] for e in ev_lines]
            assert "ready" in ev_kinds
            assert "pong" in ev_kinds
            assert ev_kinds.count("error") == 2
            assert "shutdown_ack" in ev_kinds
        finally:
            sess.close()

    # 4. Real subprocess smoke test of model_worker.py over stdin/stdout pipes
    worker_py = _BUNDLE_ROOT / "src" / "model_worker.py"
    p = subprocess.Popen(
        [sys.executable, "-u", str(worker_py), "--repo_dir", str(_REPO_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    try:
        assert p.stdin is not None and p.stdout is not None
        ready_ev = None
        for _ in range(20):
            line = p.stdout.readline()
            if not line:
                break
            parsed = parsing.parse_worker_event_line(line.strip())
            if parsed and parsed.get("event") == "ready":
                ready_ev = parsed
                break
        assert ready_ev is not None and int(ready_ev["pid"]) > 0

        p.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
        p.stdin.write(json.dumps({"cmd": "unload"}) + "\n")
        p.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
        p.stdin.flush()
        remaining = p.stdout.read()
        rc = p.wait(timeout=15)
        assert rc == 0
        parsed_events = [
            parsing.parse_worker_event_line(ln.strip())
            for ln in remaining.splitlines()
            if parsing.parse_worker_event_line(ln.strip()) is not None
        ]
        ev_names = [e["event"] for e in parsed_events]
        assert "pong" in ev_names
        assert "shutdown_ack" in ev_names
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)


# ---------------------------------------------------------------------------
# Part 2 & 3: Real ChimeraX --offscreen + PyQt6 offscreen integration suite
# ---------------------------------------------------------------------------

def run_chimerax_integration_suite(session) -> None:
    """Runs inside a real ChimeraX --offscreen session with QT_QPA_PLATFORM=offscreen."""
    import json
    from PyQt6.QtWidgets import QApplication, QWidget, QScrollArea
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PIL import Image

    from chimerax.core.commands import run
    from chimerax.atomic import Structure, PseudobondGroup, selected_atoms

    parsing, tool_mod, commands_mod = _load_bundle_modules()

    app = QApplication.instance() or QApplication(["chimerax_esm_msr_test"])

    class _ShimMainToolWindow:
        def __init__(self, tool_instance, **kwargs):
            self.tool_instance = tool_instance
            self.ui_area = QWidget()
            self.ui_area.resize(520, 780)

        def manage(self, placement=None, **kwargs):
            self.ui_area.show()

        def cleanup(self):
            self.ui_area.close()

    orig_mtw = tool_mod.MainToolWindow
    tool_mod.MainToolWindow = _ShimMainToolWindow

    work_dir = Path(tempfile.mkdtemp(prefix="cx_esm_msr_inttest_"))
    xdg_dir = work_dir / "xdg"
    xdg_dir.mkdir()
    old_xdg = os.environ.get("XDG_CONFIG_HOME")
    os.environ["XDG_CONFIG_HOME"] = str(xdg_dir)

    try:
        fx = generate_synthetic_fixtures(work_dir / "fixtures")

        opened = run(session, f'open "{fx["pdb"]}"')
        wt_model = opened[0]
        assert isinstance(wt_model, Structure)

        # User-owned pseudobond group to verify ESM-MSR NEVER deletes user pbonds
        user_pbg = session.pb_manager.get_group("User Custom Bonds")
        if getattr(user_pbg, "id", None) is None:
            session.models.add([user_pbg])
        ca_atoms = [a for a in wt_model.atoms if a.name == "CA" and a.residue.chain_id == "B"]
        user_pbg.new_pseudobond(ca_atoms[0], ca_atoms[1])
        assert len(user_pbg.pseudobonds) == 1

        # Instantiate real ESM_MSR_Tool
        tool = tool_mod.ESM_MSR_Tool(session, "ESM_MSR")
        app.processEvents()

        # Verify QScrollArea wrapping, v0.4 + v0.5 widgets, and collapsible log console
        assert isinstance(tool.tabs.widget(0), QScrollArea)
        assert isinstance(tool.tabs.widget(1), QScrollArea)
        assert tool.model_dtype_combobox.count() == 3
        assert [tool.model_dtype_combobox.itemText(i) for i in range(3)] == ["float32", "bfloat16", "float16"]
        assert tool.batch_size_spinbox.value() == 1
        assert tool.mask_strategy_combobox.itemText(0) == "Checkpoint default"
        assert tool.display_mode_combo.findText("Top-M Ranked Pairs") >= 0
        assert tool.palette_combobox.count() == 5
        assert tool.palette_combobox.currentData() == "purple_white_green"
        assert tool.exclude_mut_cys_checkbox.isChecked()
        assert not tool.exclude_wt_cys_checkbox.isChecked()
        assert not tool.exclude_wt_pro_checkbox.isChecked()
        assert not tool.exclude_mut_pro_checkbox.isChecked()

        # Collapsible log console: collapsed by default, toggles cleanly, appends & clears
        assert not tool.toggle_log_button.isChecked()
        assert not tool.log_console.isVisible()
        tool.toggle_log_button.setChecked(True)
        app.processEvents()
        assert tool.log_console.isVisible()
        assert "Hide" in tool.toggle_log_button.text()
        tool._append_log("[Stage 1/2] test log line")
        assert "[Stage 1/2] test log line" in tool.log_console.toPlainText()
        tool.clear_log_button.click()
        assert tool.log_console.toPlainText() == ""
        tool.toggle_log_button.setChecked(False)

        # Bi-directional sync between Tab 1 fast_top_m_spinbox and Tab 2 top_m_pairs_spinbox
        tool.fast_top_m_spinbox.setValue(7)
        assert tool.top_m_pairs_spinbox.value() == 7
        tool.top_m_pairs_spinbox.setValue(4)
        assert tool.fast_top_m_spinbox.value() == 4

        # Auto-Detect Python env button
        tool._handle_auto_detect_python_env()
        app.processEvents()
        if tool._discovered_envs:
            assert tool.detected_env_combo.count() == len(tool._discovered_envs)
            assert tool.python_env_edit.text().strip() == tool._discovered_envs[0].python_path

        # _grab_selection scopes to target model & chain and preserves negative resnum + icode
        run(session, f"select #{wt_model.id_string}/A:-2,15A | #{wt_model.id_string}/B:10")
        QTest.mouseClick(tool.grab_sel_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert tool.selected_residues_edit.text() == "-2,15A", f"Got: {tool.selected_residues_edit.text()!r}"

        # Pre-flight validation
        tool.base_repo_path_edit.setText("")
        QTest.mouseClick(tool.run_prediction_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert tool._temp_dir_to_cleanup is None
        assert "Error:" in tool.status_label.text()

        # ---- Subprocess argv verification (Modes 1, zero-shot, and Mode 4 Fast Top-N Doubles) ----
        started_calls = []

        class _FakeProc:
            def __init__(self):
                self._state = tool_mod._PROC_NOT_RUNNING
                self._wd = ""
                self._env = None
                self.readyReadStandardOutput = type("_Sig", (), {"connect": lambda self, fn: None})()
                self.errorOccurred = type("_Sig", (), {"connect": lambda self, fn: None})()
                self.finished = type("_Sig", (), {"connect": lambda self, fn: None})()

            def setProcessChannelMode(self, mode):
                self._mode = mode

            def setWorkingDirectory(self, wd):
                self._wd = wd

            def setProcessEnvironment(self, env):
                self._env = env

            def state(self):
                return self._state

            def processId(self):
                return 0  # Test P0 #1 pid=0 guard

            def kill(self):
                self._state = tool_mod._PROC_NOT_RUNNING

            def waitForFinished(self, _ms):
                return True

            def start(self, program, args):
                self._state = 2
                started_calls.append((program, list(args), self._wd, self._env.value("PYTHONPATH", "")))

            def deleteLater(self):
                pass

        local_lora_dir = work_dir / "local_esm3_lora"
        local_lora_dir.mkdir(exist_ok=True)
        local_hp = local_lora_dir / "hparams.yaml"
        local_hp.write_text("backbone: esm3_sm_open_v0\nlora_alpha_wt: 4\nlora_alpha_mt: 16\n", encoding="utf-8")
        local_ckpt = local_lora_dir / "lora_seed1.safetensors"
        local_ckpt.write_bytes(b"fake_safetensors")

        out_csv_target = work_dir / "pred_out.csv"
        tool.base_repo_path_edit.setText(str(_REPO_ROOT))
        tool.python_env_edit.setText(sys.executable)
        tool.script_output_csv_path_edit.setText(str(out_csv_target))
        tool.checkpoint_path_edit.setText(str(local_ckpt))
        tool.config_file_edit.setText("")
        tool.model_dtype_combobox.setCurrentText("bfloat16")
        tool.sigma_spinbox.setValue(0.5)
        tool.radio_full.setChecked(True)
        # Verify default Mode 1 singles uses WT-view (--skip_reverse) automatically, and Advanced Model Options can override to Dual-view!
        tool.mode_combobox.setCurrentText("singles")
        app.processEvents()
        assert tool.inference_view_combobox.currentData() == ""
        assert tool._should_skip_reverse() is True
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 1
            _prog_s, args_s, _wd_s, _py_s = started_calls[-1]
            assert "--mode" in args_s and args_s[args_s.index("--mode") + 1] == "singles"
            assert "--skip_reverse" in args_s, "Default singles screening must pass --skip_reverse (WT-view)"
            tool._stop_prediction_script(silent=True)

            # Override to Force Dual-view in Advanced Model Options -> omits --skip_reverse on singles
            tool.inference_view_combobox.setCurrentIndex(tool.inference_view_combobox.findData("dual_view"))
            assert tool._should_skip_reverse() is False
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 2
            _prog_sd, args_sd, _wd_sd, _py_sd = started_calls[-1]
            assert "--mode" in args_sd and args_sd[args_sd.index("--mode") + 1] == "singles"
            assert "--skip_reverse" not in args_sd
            tool._stop_prediction_script(silent=True)

            # Reset to Auto and switch to singles+doubles -> Dual-view (no --skip_reverse)
            tool.inference_view_combobox.setCurrentIndex(0)
            tool.mode_combobox.setCurrentText("singles+doubles")
            assert tool._should_skip_reverse() is False
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 3
            prog, args, wd, pypath = started_calls[-1]
            assert prog == os.path.normpath(os.path.abspath(sys.executable))
            assert args[0] == "-u"
            assert "--model_dtype" in args and args[args.index("--model_dtype") + 1] == "bfloat16"
            assert "--checkpoint_path" in args
            assert "--mode" in args and args[args.index("--mode") + 1] == "singles+doubles"
            assert "--skip_reverse" not in args
            assert "--mask_strategy" not in args
            assert os.path.isdir(wd) and wd.startswith(tempfile.gettempdir())
            assert str(_REPO_ROOT / "src") in pypath

            with patch.object(tool_mod.subprocess, "run") as mock_sub_run:
                tool._stop_prediction_script(silent=False)
                mock_sub_run.assert_not_called()

        # Verify macOS defaults to 'cpu' (not 'mps') and selecting 'mps' shows the experimental warning
        with patch.object(tool_mod.platform, "system", return_value="Darwin"), patch.object(tool_mod.platform, "machine", return_value="arm64"):
            with patch.object(tool.settings, "value", return_value=""):
                assert tool._detect_default_device() == "cpu"
        prev_dev = tool.device_combobox.currentText()
        tool.device_combobox.setCurrentText("mps")
        app.processEvents()
        assert tool.compute_warning_label.isVisible() and "experimental" in tool.compute_warning_label.text().lower()
        tool.device_combobox.setCurrentText(prev_dev)
        app.processEvents()

        # Mode 3 (Fast Top-N Multis) argv with default order=2 (Doubles), top_n=1_000_000, Cys/Pro filters, and distance threshold
        assert not hasattr(tool, "radio_csv") and not hasattr(tool, "subset_df_edit")
        assert tool.radio_explicit.text() == "2. Direct Mutations:"
        assert tool.radio_fast_doubles.text() == "3. Fast Top-N Multis (2-Stage):"
        assert tool.radio_combinatorial.text() == "4. Combinatorial Screen:"
        assert [tool.fast_order_combobox.itemData(i) for i in range(tool.fast_order_combobox.count())] == list(range(2, 11))
        assert tool.fast_order_combobox.currentData() == 2 and "Doubles" in tool.fast_order_combobox.currentText()
        assert not tool.fast_order_combobox.isEnabled()  # Disabled while Mode 1 is active
        tool.radio_fast_doubles.setChecked(True)
        assert tool.fast_order_combobox.isEnabled()
        assert not tool.inference_view_combobox.isEnabled()
        tool.fast_top_n_spinbox.setValue(1_000_000)
        tool.fast_filter_cys_pro_checkbox.setChecked(True)
        tool.fast_enable_dist_checkbox.setChecked(True)
        tool.fast_dist_spinbox.setValue(12.5)
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 4
            _prog4, args4, _wd4, _py4 = started_calls[-1]
            assert args4[0] == "-u"
            assert args4[1].endswith("fast_doubles.py")
            assert "--order" in args4 and args4[args4.index("--order") + 1] == "2"
            assert "--top_n" in args4 and args4[args4.index("--top_n") + 1] == "1000000"
            assert "--exclude_wt_cys" in args4 and "--exclude_mut_pro" in args4
            assert "--distance_threshold" in args4 and args4[args4.index("--distance_threshold") + 1] == "12.5"
            assert "--repo_dir" in args4
            tool._stop_prediction_script(silent=True)

        # Reset Mode 4 filters and test manual zero-LoRA (empty checkpoint + hparams.yaml + sigma=0.0 -> inline warning!)
        tool.fast_filter_cys_pro_checkbox.setChecked(False)
        tool.fast_enable_dist_checkbox.setChecked(False)
        tool.radio_full.setChecked(True)
        tool.checkpoint_path_edit.setText("")
        tool.config_file_edit.setText(str(local_hp))
        tool.sigma_spinbox.setValue(0.0)
        app.processEvents()
        assert tool.sigma_zero_warning_label.isVisible()
        assert "Zero-shot" in tool.sigma_zero_warning_label.text()
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 5
            _prog, args2, _wd2, _pypath2 = started_calls[-1]
            assert "--checkpoint_path" not in args2
            assert "--hparams_path" in args2
            assert "--sigma" in args2 and args2[args2.index("--sigma") + 1] == "0.0"
            tool._stop_prediction_script(silent=True)

        # ---- Zero-shot ESM3 preset: auto-sets & locks controls, hides warnings, works in Mode 1 & Mode 4, restores defaults on uncheck ----
        tool.checkpoint_path_edit.setText(str(local_ckpt))
        tool.config_file_edit.setText("")
        tool.sigma_spinbox.setValue(1.0)
        assert not tool.sigma_zero_warning_label.isVisible()

        tool.zero_shot_checkbox.setChecked(True)
        app.processEvents()
        assert tool.sigma_spinbox.value() == 0.0 and not tool.sigma_spinbox.isEnabled()
        assert tool.mask_strategy_combobox.currentData() == "independent" and not tool.mask_strategy_combobox.isEnabled()
        assert tool.plddt_mode_combobox.currentData() == "one" and not tool.plddt_mode_combobox.isEnabled()
        assert not tool.enable_calibration_checkbox.isChecked() and not tool.enable_calibration_checkbox.isEnabled()
        assert not tool.checkpoint_path_edit.isEnabled() and not tool.config_file_edit.isEnabled()
        assert not tool.per_head_mask_checkbox.isEnabled() and not tool.per_head_alpha_checkbox.isEnabled()
        assert not tool.manual_cal_checkbox.isEnabled()
        assert not tool.sigma_zero_warning_label.isVisible()
        assert not tool.file_warning_label.isVisible()

        # Zero-shot Mode 1 argv
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 6
            _prog_zs, args_zs, _wd_zs, _py_zs = started_calls[-1]
            assert "--zero_shot" in args_zs
            assert "--checkpoint_path" not in args_zs
            assert "--hparams_path" not in args_zs
            assert "--mask_strategy" in args_zs and args_zs[args_zs.index("--mask_strategy") + 1] == "independent"
            assert "--plddt_mode" in args_zs and args_zs[args_zs.index("--plddt_mode") + 1] == "one"
            assert "--disable_calibration" in args_zs
            tool._stop_prediction_script(silent=True)

        # Zero-shot Mode 4 (Fast Top-N Doubles) also works without checkpoint!
        tool.radio_fast_doubles.setChecked(True)
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 7
            _prog_zs4, args_zs4, _wd_zs4, _py_zs4 = started_calls[-1]
            assert args_zs4[1].endswith("fast_doubles.py")
            assert "--zero_shot" in args_zs4
            assert "--checkpoint_path" not in args_zs4
            assert "--disable_calibration" in args_zs4
            tool._stop_prediction_script(silent=True)

        # Unchecking Zero-shot restores ALL boxes to defaults and preserves checkpoint path
        tool.radio_full.setChecked(True)
        tool.zero_shot_checkbox.setChecked(False)
        app.processEvents()
        assert tool.sigma_spinbox.value() == 1.0 and tool.sigma_spinbox.isEnabled()
        assert tool.mask_strategy_combobox.currentIndex() == 0 and tool.mask_strategy_combobox.isEnabled()
        assert tool.plddt_mode_combobox.currentIndex() == 0 and tool.plddt_mode_combobox.isEnabled()
        assert tool.enable_calibration_checkbox.isChecked() and tool.enable_calibration_checkbox.isEnabled()
        assert tool.checkpoint_path_edit.isEnabled()
        assert "lora_seed1.safetensors" in tool.checkpoint_path_edit.text()

        # ---- Collapsible Advanced Model Options: per-head masking, per-head LoRA alpha, pLDDT, manual calibration ----
        assert not tool.advanced_options_frame.isVisible()
        tool.toggle_advanced_button.setChecked(True)
        app.processEvents()
        assert tool.advanced_options_frame.isVisible()
        assert "▾" in tool.toggle_advanced_button.text()

        # Per-head masking disables symmetric mask dropdown; per-head alpha disables tied sigma
        tool.per_head_mask_checkbox.setChecked(True)
        tool.wt_mask_combobox.setCurrentIndex(tool.wt_mask_combobox.findData("none"))
        tool.mt_mask_combobox.setCurrentIndex(tool.mt_mask_combobox.findData("independent"))
        tool.per_head_alpha_checkbox.setChecked(True)
        tool.lora_alpha_wt_spinbox.setValue(2.0)
        tool.lora_alpha_mt_spinbox.setValue(12.0)
        tool.plddt_mode_combobox.setCurrentIndex(tool.plddt_mode_combobox.findData("infer"))
        tool.manual_cal_checkbox.setChecked(True)
        tool.cal_scale_wt_spinbox.setValue(0.35)
        tool.cal_bias_wt_spinbox.setValue(-0.12)
        tool.cal_scale_mt_spinbox.setValue(0.25)
        tool.cal_bias_mt_spinbox.setValue(0.08)
        app.processEvents()
        assert not tool.mask_strategy_combobox.isEnabled()
        assert not tool.sigma_spinbox.isEnabled()
        assert not tool.sigma_zero_warning_label.isVisible()

        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert len(started_calls) == 8
            _prog_adv, args_adv, _wd_adv, _py_adv = started_calls[-1]
            assert "--sigma" not in args_adv
            assert "--mask_strategy" not in args_adv
            assert "--lora_alpha_wt" in args_adv and args_adv[args_adv.index("--lora_alpha_wt") + 1] == "2.0"
            assert "--lora_alpha_mt" in args_adv and args_adv[args_adv.index("--lora_alpha_mt") + 1] == "12.0"
            assert "--mask_strategy_wt" in args_adv and args_adv[args_adv.index("--mask_strategy_wt") + 1] == "none"
            assert "--mask_strategy_mt" in args_adv and args_adv[args_adv.index("--mask_strategy_mt") + 1] == "independent"
            assert "--plddt_mode" in args_adv and args_adv[args_adv.index("--plddt_mode") + 1] == "infer"
            assert "--cal_scale_wt" in args_adv and args_adv[args_adv.index("--cal_scale_wt") + 1] == "0.35"
            assert "--cal_bias_wt" in args_adv and args_adv[args_adv.index("--cal_bias_wt") + 1] == "-0.12"
            assert "--cal_scale_mt" in args_adv and args_adv[args_adv.index("--cal_scale_mt") + 1] == "0.25"
            assert "--cal_bias_mt" in args_adv and args_adv[args_adv.index("--cal_bias_mt") + 1] == "0.08"
            assert "--disable_calibration" not in args_adv
            tool._stop_prediction_script(silent=True)

            # Force WT-view only override on singles+doubles passes --skip_reverse
            tool.inference_view_combobox.setCurrentIndex(tool.inference_view_combobox.findData("wt_only"))
            tool._initiate_run_prediction_script()
            assert "--skip_reverse" in started_calls[-1][1]
            tool._stop_prediction_script(silent=True)
            tool.inference_view_combobox.setCurrentIndex(0)

        # Unchecking Enable calibration heads disables manual calibration override and passes --disable_calibration
        tool.enable_calibration_checkbox.setChecked(False)
        app.processEvents()
        assert not tool.manual_cal_checkbox.isChecked()
        assert not tool.manual_cal_checkbox.isEnabled()
        assert not tool.cal_scale_wt_spinbox.isEnabled()

        # Reset advanced overrides cleanly before ESMC / HF download tests
        tool.enable_calibration_checkbox.setChecked(True)
        tool.per_head_mask_checkbox.setChecked(False)
        tool.per_head_alpha_checkbox.setChecked(False)
        tool.plddt_mode_combobox.setCurrentIndex(0)
        tool.toggle_advanced_button.setChecked(False)

        # ---- Base Model selector (ESM3-small-open / ESMC-600M / ESMC-6B), mismatch guard & HF downloads ----
        bb_values = [tool.backbone_combobox.itemData(i) for i in range(tool.backbone_combobox.count())]
        assert bb_values == ["", "esm3_sm_open_v0", "esmc_600m", "esmc_6b"]

        # Selecting ESMC-600M with an ESM3 checkpoint loaded shows mismatch warning, disables pLDDT, and blocks launch
        tool.checkpoint_path_edit.setText(str(local_ckpt))
        tool.config_file_edit.setText("")
        tool.backbone_combobox.setCurrentIndex(tool.backbone_combobox.findData("esmc_600m"))
        app.processEvents()
        assert not tool.plddt_mode_combobox.isEnabled()
        assert tool.file_warning_label.isVisible()
        assert "ESMC-600M" in tool.file_warning_label.text()
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "critical"):
            before_n = len(started_calls)
            tool._initiate_run_prediction_script()
            assert len(started_calls) == before_n  # Blocked by mismatch pre-flight check

        # Selecting ESMC-6B + Zero-shot clears mismatch warning, keeps Base Model & Download enabled, omits --plddt_mode
        tool.backbone_combobox.setCurrentIndex(tool.backbone_combobox.findData("esmc_6b"))
        tool.zero_shot_checkbox.setChecked(True)
        app.processEvents()
        assert not tool.file_warning_label.isVisible()
        assert tool.backbone_combobox.isEnabled()
        assert tool.download_base_model_button.isEnabled()
        assert not tool.download_hf_lora_button.isEnabled()
        assert not tool.plddt_mode_combobox.isEnabled()

        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            _prog_6b, args_6b, _wd_6b, _py_6b = started_calls[-1]
            assert "--backbone" in args_6b and args_6b[args_6b.index("--backbone") + 1] == "esmc_6b"
            assert "--zero_shot" in args_6b
            assert "--mask_strategy" in args_6b and args_6b[args_6b.index("--mask_strategy") + 1] == "independent"
            assert "--disable_calibration" in args_6b
            assert "--plddt_mode" not in args_6b
            tool._stop_prediction_script(silent=True)

        # Mode 4 (Fast Top-N Multis) also forwards --backbone esmc_6b without --plddt_mode, plus --order 3 and --order 10
        tool.radio_fast_doubles.setChecked(True)
        for test_ord, expect_word in ((3, "Triples"), (10, "10-Mutants")):
            tool.fast_order_combobox.setCurrentIndex(tool.fast_order_combobox.findData(test_ord))
            with patch.object(tool_mod, "QProcess", _FakeProc):
                tool._initiate_run_prediction_script()
                _prog_6b4, args_6b4, _wd_6b4, _py_6b4 = started_calls[-1]
                assert args_6b4[1].endswith("fast_doubles.py")
                assert "--order" in args_6b4 and args_6b4[args_6b4.index("--order") + 1] == str(test_ord)
                assert "--backbone" in args_6b4 and args_6b4[args_6b4.index("--backbone") + 1] == "esmc_6b"
                assert "--plddt_mode" not in args_6b4
                tool._on_proc_finished(0, tool_mod._PROC_NORMAL_EXIT)
                assert expect_word in tool.status_label.text()
        tool.fast_order_combobox.setCurrentIndex(tool.fast_order_combobox.findData(2))
        tool.radio_full.setChecked(True)
        tool.zero_shot_checkbox.setChecked(False)
        tool.backbone_combobox.setCurrentIndex(0)  # Auto (from checkpoint)
        app.processEvents()

        # ---- Mode 4 (Combinatorial Screen): positions, >4 warning, Deterministic & MCMC argv ----
        assert tool.radio_combinatorial.text() == "4. Combinatorial Screen:"
        assert not tool.comb_positions_edit.isEnabled()  # Disabled in Mode 1
        assert not tool.comb_warning_label.isVisible()

        tool.radio_combinatorial.setChecked(True)
        app.processEvents()
        assert tool.comb_positions_edit.isEnabled()
        assert tool.comb_grab_sel_button.isEnabled()
        assert tool.comb_strategy_combobox.currentData() == "deterministic"
        assert tool.comb_max_muts_spinbox.value() == 0  # Default: All (k)
        assert not tool.comb_mcmc_widget.isVisible()
        assert tool.inference_view_combobox.isEnabled()

        # Grab Selection populates Mode 5 positions independently without overwriting Mode 1
        tool.selected_residues_edit.setText("14,16")
        run(session, f"select #{wt_model.id_string}/A:-2,15A")
        QTest.mouseClick(tool.comb_grab_sel_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert tool.comb_positions_edit.text() == "-2,15A"
        assert tool.selected_residues_edit.text() == "14,16"
        assert "399" in tool.comb_warning_label.text()
        assert "Exponential" not in tool.comb_warning_label.text()

        # Empty or 1 position in Mode 5 is blocked pre-flight
        tool.comb_positions_edit.setText("15A")
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "critical"):
            before_c = len(started_calls)
            tool._initiate_run_prediction_script()
            assert len(started_calls) == before_c

        # >4 positions triggers live exponential warning & Deterministic confirmation dialog
        tool.comb_positions_edit.setText("-2,14,15,15A,16")
        app.processEvents()
        assert tool.comb_warning_label.isVisible()
        assert "Exponential" in tool.comb_warning_label.text() and "3,199,999" in tool.comb_warning_label.text()
        tool.comb_max_muts_spinbox.setValue(2)
        app.processEvents()
        assert "3,705" in tool.comb_warning_label.text()

        # Deterministic with >4 positions in interactive GUI: clicking No cancels; clicking Yes launches combinatorial_screen.py
        no_btn = tool_mod._qt_enum(tool_mod.QMessageBox, "StandardButton", "No")
        yes_btn = tool_mod._qt_enum(tool_mod.QMessageBox, "StandardButton", "Yes")
        interactive_ui = types.SimpleNamespace(
            is_gui=True,
            main_window=None,
            thread_safe=getattr(session.ui, "thread_safe", lambda fn, *a, **k: fn(*a, **k)),
        )
        with (
            patch.object(session, "ui", interactive_ui),
            patch.dict(os.environ, {"QT_QPA_PLATFORM": "xcb"}),
            patch.object(tool, "_offer_env_setup_if_missing", return_value=False),
            patch.object(tool_mod, "QProcess", _FakeProc),
            patch.object(tool_mod.QMessageBox, "warning", return_value=no_btn) as mock_warn,
        ):
            before_c = len(started_calls)
            tool._initiate_run_prediction_script()
            assert mock_warn.called
            assert len(started_calls) == before_c
        with (
            patch.object(session, "ui", interactive_ui),
            patch.dict(os.environ, {"QT_QPA_PLATFORM": "xcb"}),
            patch.object(tool, "_offer_env_setup_if_missing", return_value=False),
            patch.object(tool_mod, "QProcess", _FakeProc),
            patch.object(tool_mod.QMessageBox, "warning", return_value=yes_btn) as mock_warn,
        ):
            tool._initiate_run_prediction_script()
            assert mock_warn.called
            _prog_cd, args_cd, _wd_cd, _py_cd = started_calls[-1]
            assert args_cd[1].endswith("combinatorial_screen.py")
            assert "--positions=-2,14,15,15A,16" in args_cd
            assert "--strategy" in args_cd and args_cd[args_cd.index("--strategy") + 1] == "deterministic"
            assert "--max_mutations" in args_cd and args_cd[args_cd.index("--max_mutations") + 1] == "2"
            assert "--temperature" not in args_cd
            tool._on_proc_finished(0, tool_mod._PROC_NORMAL_EXIT)
            assert "Combinatorial Screen (Deterministic) completed" in tool.status_label.text()
            assert tool._auto_select_top_m_on_load is True

        # Switch to Heuristic (MCMC): reveals MCMC controls, no Deterministic popup, passes T/steps/chains/seed/filter/skip_reverse
        tool.comb_strategy_combobox.setCurrentIndex(tool.comb_strategy_combobox.findData("mcmc"))
        app.processEvents()
        assert tool.comb_mcmc_widget.isVisible()
        assert tool.comb_temp_spinbox.isEnabled() and tool.comb_steps_spinbox.isEnabled() and tool.comb_chains_spinbox.isEnabled()
        tool.comb_temp_spinbox.setValue(0.75)
        tool.comb_steps_spinbox.setValue(150)
        tool.comb_chains_spinbox.setValue(6)
        tool.comb_seed_spinbox.setValue(7)
        tool.comb_max_muts_spinbox.setValue(3)
        tool.comb_exclude_mut_cp_checkbox.setChecked(True)
        tool.inference_view_combobox.setCurrentIndex(tool.inference_view_combobox.findData("wt_only"))
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "warning") as mock_warn_mcmc:
            tool._initiate_run_prediction_script()
            mock_warn_mcmc.assert_not_called()
            _prog_cm, args_cm, _wd_cm, _py_cm = started_calls[-1]
            assert args_cm[1].endswith("combinatorial_screen.py")
            assert "--strategy" in args_cm and args_cm[args_cm.index("--strategy") + 1] == "mcmc"
            assert "--temperature" in args_cm and args_cm[args_cm.index("--temperature") + 1] == "0.75"
            assert "--mcmc_steps" in args_cm and args_cm[args_cm.index("--mcmc_steps") + 1] == "150"
            assert "--mcmc_chains" in args_cm and args_cm[args_cm.index("--mcmc_chains") + 1] == "6"
            assert "--seed" in args_cm and args_cm[args_cm.index("--seed") + 1] == "7"
            assert "--max_mutations" in args_cm and args_cm[args_cm.index("--max_mutations") + 1] == "3"
            assert "--exclude_mut_cys" in args_cm and "--exclude_mut_pro" in args_cm
            assert "--skip_reverse" in args_cm
            tool._on_proc_finished(0, tool_mod._PROC_NORMAL_EXIT)
            assert "Combinatorial Screen (MCMC) completed" in tool.status_label.text()

        # Restore Mode 1 & defaults before remaining tests
        tool.inference_view_combobox.setCurrentIndex(0)
        tool.comb_exclude_mut_cp_checkbox.setChecked(False)
        tool.comb_max_muts_spinbox.setValue(0)
        tool.comb_strategy_combobox.setCurrentIndex(0)
        tool.radio_full.setChecked(True)
        app.processEvents()

        # ---- Pre-specified Backbone Mutations UI, Validation, Auto Dual-View, & Subprocess Dispatch ----
        assert hasattr(tool, "backbone_muts_edit") and hasattr(tool, "backbone_ref_combobox")
        assert tool.backbone_muts_edit.text() == ""
        assert tool.backbone_ref_combobox.currentData() == "background"
        assert not tool.backbone_muts_status_label.isVisible()

        # Live validation catches syntax, synonymous, missing position, and WT mismatch against open PDB
        tool.backbone_muts_edit.setText("A-2A")
        app.processEvents()
        assert tool.backbone_muts_status_label.isVisible() and "Synonymous" in tool.backbone_muts_status_label.text()
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "critical"):
            before_bb = len(started_calls)
            tool._initiate_run_prediction_script()
            assert len(started_calls) == before_bb

        tool.backbone_muts_edit.setText("G-2V")  # pos -2 is ALA, not GLY
        app.processEvents()
        assert "WT mismatch" in tool.backbone_muts_status_label.text()
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "critical"):
            before_bb = len(started_calls)
            tool._initiate_run_prediction_script()
            assert len(started_calls) == before_bb

        # Valid Backbone Muts (A-2V) + Ref='background': Mode 1 singles keeps fast WT-view (--skip_reverse) & calls backbone_screen.py
        tool.mode_combobox.setCurrentText("singles")
        tool.backbone_muts_edit.setText("A-2V")
        tool.backbone_ref_combobox.setCurrentIndex(tool.backbone_ref_combobox.findData("background"))
        app.processEvents()
        assert "Fixed background" in tool.backbone_muts_status_label.text()
        assert tool._should_skip_reverse() is True
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            _p_bb1, args_bb1, _wd_bb1, _py_bb1 = started_calls[-1]
            assert args_bb1[1].endswith("backbone_screen.py")
            assert "--backbone_mutation" in args_bb1 and args_bb1[args_bb1.index("--backbone_mutation") + 1] == "A-2V"
            assert "--backbone_ref" in args_bb1 and args_bb1[args_bb1.index("--backbone_ref") + 1] == "background"
            assert "--skip_reverse" in args_bb1
            tool._stop_prediction_script(silent=True)

        # Switch Ref -> 'wt' (Original WT compound): Auto Inference View switches Mode 1 singles to Dual-view (NO --skip_reverse)!
        tool.backbone_ref_combobox.setCurrentIndex(tool.backbone_ref_combobox.findData("wt"))
        app.processEvents()
        assert "Fixed WT compound" in tool.backbone_muts_status_label.text()
        assert tool._should_skip_reverse() is False
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            _p_bb2, args_bb2, _wd_bb2, _py_bb2 = started_calls[-1]
            assert args_bb2[1].endswith("backbone_screen.py")
            assert args_bb2[args_bb2.index("--backbone_ref") + 1] == "wt"
            assert "--skip_reverse" not in args_bb2
            assert "--calculate_distances" in args_bb2
            tool._stop_prediction_script(silent=True)

        # Forcing WT-view only in Original WT compound mode displays live amber warning
        tool.inference_view_combobox.setCurrentIndex(tool.inference_view_combobox.findData("wt_only"))
        app.processEvents()
        assert "strictly additive" in tool.backbone_muts_status_label.text()
        tool.inference_view_combobox.setCurrentIndex(0)

        # Overlap rejection in Mode 2 Direct Mutations & Mode 4 Combinatorial Screen
        tool.radio_explicit.setChecked(True)
        tool.mutations_edit.setText("A-2I,L14I")
        app.processEvents()
        assert "Overlap error" in tool.backbone_muts_status_label.text()
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "critical"):
            before_bb = len(started_calls)
            tool._initiate_run_prediction_script()
            assert len(started_calls) == before_bb

        tool.radio_combinatorial.setChecked(True)
        tool.comb_positions_edit.setText("-2,14,15A")
        app.processEvents()
        assert "Overlap error" in tool.backbone_muts_status_label.text()
        with patch.object(tool_mod, "QProcess", _FakeProc), patch.object(tool_mod.QMessageBox, "critical"):
            before_bb = len(started_calls)
            tool._initiate_run_prediction_script()
            assert len(started_calls) == before_bb

        # Non-overlapping Mode 4 Combinatorial & Mode 3 Fast Top-N forward --backbone_mutation & --backbone_ref
        tool.comb_positions_edit.setText("14,15A")
        app.processEvents()
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            _p_bbc, args_bbc, _wd_bbc, _py_bbc = started_calls[-1]
            assert args_bbc[1].endswith("combinatorial_screen.py")
            assert args_bbc[args_bbc.index("--backbone_mutation") + 1] == "A-2V"
            assert args_bbc[args_bbc.index("--backbone_ref") + 1] == "wt"
            tool._stop_prediction_script(silent=True)

        tool.radio_fast_doubles.setChecked(True)
        app.processEvents()
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            _p_bbf, args_bbf, _wd_bbf, _py_bbf = started_calls[-1]
            assert args_bbf[1].endswith("fast_doubles.py")
            assert args_bbf[args_bbf.index("--backbone_mutation") + 1] == "A-2V"
            assert args_bbf[args_bbf.index("--backbone_ref") + 1] == "wt"
            tool._stop_prediction_script(silent=True)

        # Clear Backbone Muts & restore Mode 1 before remaining tests
        tool.backbone_muts_edit.setText("")
        tool.backbone_ref_combobox.setCurrentIndex(0)
        tool.radio_full.setChecked(True)
        app.processEvents()
        assert not tool.backbone_muts_status_label.isVisible()

        # ---- Persistent Model Cache Worker UI & Lifecycle (default OFF!) ----
        assert tool.keep_model_cached_checkbox.isChecked() is False
        assert tool.cache_options_frame.isHidden() is True
        assert tool.worker_proc is None

        # Enable opt-in caching -> reveals collapsible controls (Offload to RAM default, 10 min timeout)
        tool.device_combobox.setCurrentText("cuda")
        tool.keep_model_cached_checkbox.setChecked(True)
        app.processEvents()
        assert tool.cache_options_frame.isHidden() is False
        assert tool.cache_idle_policy_combobox.currentData() == "offload_ram"
        assert tool.cache_timeout_spinbox.value() == 10
        assert tool.unload_model_button.isEnabled() is False

        worker_started = []
        worker_written = []

        class _FakeWorkerProc:
            def __init__(self):
                self._state = tool_mod._PROC_NOT_RUNNING
                self._wd = ""
                self._env = None
                self._out_buf = b""
                self._closed_write = False
                self._out_cbs = []
                self._err_cbs = []
                self._fin_cbs = []
                self.readyReadStandardOutput = type(
                    "_Sig", (), {
                        "connect": lambda s, fn: self._out_cbs.append(fn),
                        "disconnect": lambda s: self._out_cbs.clear(),
                    }
                )()
                self.errorOccurred = type(
                    "_Sig", (), {
                        "connect": lambda s, fn: self._err_cbs.append(fn),
                        "disconnect": lambda s: self._err_cbs.clear(),
                    }
                )()
                self.finished = type(
                    "_Sig", (), {
                        "connect": lambda s, fn: self._fin_cbs.append(fn),
                        "disconnect": lambda s: self._fin_cbs.clear(),
                    }
                )()

            def setProcessChannelMode(self, mode):
                self._mode = mode

            def setWorkingDirectory(self, wd):
                self._wd = wd

            def setProcessEnvironment(self, env):
                self._env = env

            def state(self):
                return self._state

            def processId(self):
                return 0

            def start(self, program, args):
                self._state = 2
                worker_started.append((program, list(args), self._wd))

            def write(self, data):
                raw = bytes(data)
                worker_written.append(raw.decode("utf-8", errors="replace").strip())
                return len(raw)

            def closeWriteChannel(self):
                self._closed_write = True

            def readAllStandardOutput(self):
                out = self._out_buf
                self._out_buf = b""
                return out

            def feed_stdout(self, text):
                self._out_buf += text.encode("utf-8")
                for cb in list(self._out_cbs):
                    cb()

            def kill(self):
                self._state = tool_mod._PROC_NOT_RUNNING

            def waitForFinished(self, _ms):
                self._state = tool_mod._PROC_NOT_RUNNING
                return True

            def deleteLater(self):
                pass

        with patch.object(tool_mod, "QProcess", _FakeWorkerProc):
            # 1) First cached run (Mode 1) starts persistent worker and queues job until ready event arrives
            tool.radio_full.setChecked(True)
            tool.mode_combobox.setCurrentText("singles")
            tool._initiate_run_prediction_script()
            assert len(worker_started) == 1
            assert worker_started[0][1][1].endswith("model_worker.py")
            assert tool._worker_busy is True
            assert tool._pending_worker_job is not None
            assert tool._pending_worker_job["runner"] == "inference"
            assert len(worker_written) == 0

            # Deliver split-chunk ready + loaded status + job_done across multiple stdout pipe reads
            wproc = tool.worker_proc
            wproc.feed_stdout('[ESM_MSR_WORKER_EVENT] {"event":"rea')
            assert len(worker_written) == 0
            wproc.feed_stdout('dy","pid":999}\n')
            assert len(worker_written) == 1
            req1 = json.loads(worker_written[-1])
            assert req1["cmd"] == "run" and req1["runner"] == "inference"
            jid1 = req1["job_id"]

            wproc.feed_stdout(
                '[ESM_MSR_WORKER_EVENT] {"event":"status","state":"loaded_device","backbone":"esm3_sm_open_v0",'
                '"device":"cuda","dtype":"bfloat16","checkpoint":"lora_seed1.safetensors","has_wt_cache":true}\n'
            )
            wproc.feed_stdout(
                f'[ESM_MSR_WORKER_EVENT] {{"event":"job_done","job_id":"{jid1}","ok":true,"exit_code":0,'
                f'"output_csv":"{out_csv_target}","cache_hit":false,"elapsed_s":1.2,"error":""}}\n'
            )
            app.processEvents()
            assert tool._worker_busy is False
            assert tool.unload_model_button.isEnabled() is True
            assert tool._cache_idle_timer.isActive() is True
            # Auto-offload command was sent automatically on CUDA under default 'offload_ram' policy!
            assert json.loads(worker_written[-1]) == {"cmd": "offload"}

            wproc.feed_stdout(
                '[ESM_MSR_WORKER_EVENT] {"event":"status","state":"offloaded_cpu","backbone":"esm3_sm_open_v0",'
                '"device":"cuda","dtype":"bfloat16","checkpoint":"lora_seed1.safetensors","offloaded":true}\n'
            )
            app.processEvents()
            assert "VRAM freed" in tool.cache_status_label.text()

            # 2) Second cached run (Mode 1 + Backbone Muts) reuses SAME worker (no new worker_started!)
            tool.backbone_muts_edit.setText("A-2V")
            tool.backbone_ref_combobox.setCurrentIndex(0)
            app.processEvents()
            tool._initiate_run_prediction_script()
            assert len(worker_started) == 1  # Reused persistent worker!
            req2 = json.loads(worker_written[-1])
            assert req2["cmd"] == "run" and req2["runner"] == "backbone_screen"
            wproc.feed_stdout(
                f'[ESM_MSR_WORKER_EVENT] {{"event":"job_done","job_id":"{req2["job_id"]}","ok":true,"exit_code":0,'
                f'"output_csv":"{out_csv_target}","cache_hit":true,"elapsed_s":0.3,"error":""}}\n'
            )
            app.processEvents()
            assert "(cached model)" in tool.status_label.text()
            tool.backbone_muts_edit.setText("")

            # 3) Third cached run (Mode 3 Fast Top-N) & Fourth (Mode 4 Combinatorial) reuse SAME worker
            tool.radio_fast_doubles.setChecked(True)
            app.processEvents()
            tool._initiate_run_prediction_script()
            assert len(worker_started) == 1
            req3 = json.loads(worker_written[-1])
            assert req3["runner"] == "fast_doubles"
            wproc.feed_stdout(
                f'[ESM_MSR_WORKER_EVENT] {{"event":"job_done","job_id":"{req3["job_id"]}","ok":true,"exit_code":0,'
                f'"output_csv":"{out_csv_target}","cache_hit":true,"elapsed_s":0.4,"error":""}}\n'
            )

            tool.radio_combinatorial.setChecked(True)
            tool.comb_positions_edit.setText("14,15A")
            app.processEvents()
            tool._initiate_run_prediction_script()
            assert len(worker_started) == 1
            req4 = json.loads(worker_written[-1])
            assert req4["runner"] == "combinatorial_screen"
            # Test STOP button during active cached worker job
            tool._stop_prediction_script(silent=True)
            assert tool.worker_proc is None
            assert tool._worker_busy is False
            assert "stopped by user" in tool.cache_status_label.text().lower()

            # 4) Idle auto-unload timer & manual Unload cleanly shut down idle worker
            tool.radio_full.setChecked(True)
            tool._initiate_run_prediction_script()
            assert len(worker_started) == 2
            wproc2 = tool.worker_proc
            wproc2.feed_stdout('[ESM_MSR_WORKER_EVENT] {"event":"ready","pid":1000}\n')
            req5 = json.loads(worker_written[-1])
            wproc2.feed_stdout(
                f'[ESM_MSR_WORKER_EVENT] {{"event":"job_done","job_id":"{req5["job_id"]}","ok":true,"exit_code":0,'
                f'"output_csv":"{out_csv_target}","cache_hit":false,"elapsed_s":1.0,"error":""}}\n'
            )
            tool._on_cache_idle_timeout()
            assert tool.worker_proc is None
            assert "Auto-unloaded" in tool.cache_status_label.text()
            assert json.loads(worker_written[-1]) == {"cmd": "shutdown"}

            # Regression test (BUG #2): switching Python Env while an idle worker is alive MUST NOT wipe
            # _worker_busy or _worker_active_job_id during _launch_cached_worker_job!
            alt_py = work_dir / "alt_python_fake"
            alt_py.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_wroot = work_dir / "esm_msr_worker_cache_fake_kill"
            fake_wroot.mkdir()
            tool._initiate_run_prediction_script()
            assert tool._worker_is_running() and tool._worker_busy
            w_first = tool.worker_proc
            w_first.feed_stdout(
                f'[ESM_MSR_WORKER_EVENT] {{"event":"ready","pid":12345,"work_root":"{str(fake_wroot).replace(chr(92), "/")}"}}\n'
            )
            w_first.feed_stdout(
                f'[ESM_MSR_WORKER_EVENT] {{"event":"job_done","job_id":"{tool._worker_active_job_id}","ok":true,"exit_code":0,'
                f'"output_csv":"{out_csv_target}","cache_hit":false,"elapsed_s":0.5,"error":""}}\n'
            )
            assert not tool._worker_busy and tool._worker_is_running()
            tool.python_env_edit.setText(str(alt_py))
            tool._initiate_run_prediction_script()
            assert tool._worker_busy is True, "Switching Python Env wiped _worker_busy!"
            assert bool(tool._worker_active_job_id), "Switching Python Env wiped _worker_active_job_id!"
            assert not fake_wroot.exists(), "Old worker work_root should be cleaned up on restart"
            # Also verify STOP cleans up new worker work_root on hard kill
            fake_wroot2 = work_dir / "esm_msr_worker_cache_fake_stop"
            fake_wroot2.mkdir()
            tool._worker_work_root = str(fake_wroot2)
            tool._stop_prediction_script(silent=True)
            assert not fake_wroot2.exists(), "STOP did not clean up worker work_root!"
            tool.python_env_edit.setText(sys.executable)

        # Turn caching back OFF (default) before continuing
        tool.keep_model_cached_checkbox.setChecked(False)
        app.processEvents()
        assert tool.cache_options_frame.isHidden() is True

        # Mode 4 >4-position Deterministic must NOT block on a modal QMessageBox in offscreen/headless mode
        tool.radio_combinatorial.setChecked(True)
        tool.comb_positions_edit.setText("-2,14,15,15A,16")
        tool.comb_strategy_combobox.setCurrentIndex(tool.comb_strategy_combobox.findData("deterministic"))
        tool.comb_max_muts_spinbox.setValue(1)
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            assert tool.proc is not None, "Mode 4 >4-pos deterministic failed to start offscreen"
            tool._stop_prediction_script(silent=True)
        tool.radio_full.setChecked(True)

        # Subprocess env sanitizer strips PYTHONHOME & ChimeraX-app library entries while preserving CUDA paths
        class _FakeProcEnv:
            def __init__(self, d):
                self.d = dict(d)
            def value(self, k, default=""):
                return self.d.get(k, default)
            def insert(self, k, v):
                self.d[k] = v
            def remove(self, k):
                self.d.pop(k, None)

        fe = _FakeProcEnv({
            "PYTHONHOME": "/Applications/ChimeraX.app/Contents/Library",
            "LD_LIBRARY_PATH": f"/usr/lib/ucsf-chimerax/lib{os.pathsep}/usr/local/cuda/lib64",
            "DYLD_LIBRARY_PATH": "/Applications/ChimeraX-1.13.app/Contents/lib",
        })
        tool_mod.ESM_MSR_Tool._sanitize_inference_subprocess_env(fe)
        assert "PYTHONHOME" not in fe.d
        assert fe.d.get("LD_LIBRARY_PATH") == "/usr/local/cuda/lib64"
        assert "DYLD_LIBRARY_PATH" not in fe.d

        # Bundle helper resolver finds packaged helpers and falls back to repo_dir/ChimeraX-ESM_MSR/src/
        for helper_name in ("setup_env.py", "model_worker.py", "fast_doubles.py", "combinatorial_screen.py", "backbone_screen.py"):
            resolved = tool._resolve_bundle_helper_script(helper_name, repo_dir=str(_REPO_ROOT))
            assert resolved and os.path.isfile(resolved), f"Helper {helper_name} not resolved"
        with patch.object(tool_mod.os.path, "dirname", return_value=str(work_dir / "nonexistent_pkg_dir")):
            fb_resolved = tool._resolve_bundle_helper_script("model_worker.py", repo_dir=str(_REPO_ROOT))
            assert fb_resolved == str(_REPO_ROOT / "ChimeraX-ESM_MSR" / "src" / "model_worker.py")

        # Direct hf:// URI in Checkpoint field passes through cleanly without missing-file error
        tool.checkpoint_path_edit.setText("hf://sareeves96/esm-msr/lora_seed1.safetensors")
        app.processEvents()
        assert not tool.file_warning_label.isVisible()
        with patch.object(tool_mod, "QProcess", _FakeProc):
            tool._initiate_run_prediction_script()
            _prog_hf, args_hf, _wd_hf, _py_hf = started_calls[-1]
            assert "--checkpoint_path" in args_hf
            assert args_hf[args_hf.index("--checkpoint_path") + 1] == "hf://sareeves96/esm-msr/lora_seed1.safetensors"
            tool._stop_prediction_script(silent=True)
        tool.checkpoint_path_edit.setText(str(local_ckpt))

        # Programmatic base-model download launches `python -u -m esm_msr.downloads base --backbone esmc_6b`
        with patch.object(tool_mod, "QProcess", _FakeProc):
            ok_dl_base = tool.start_base_model_download(backbone="esmc_6b")
            assert ok_dl_base
            _prog_dlb, args_dlb, _wd_dlb, _py_dlb = started_calls[-1]
            assert args_dlb[:5] == ["-u", "-m", "esm_msr.downloads", "base", "--backbone"]
            assert args_dlb[5] == "esmc_6b"
            tool._last_download_result = {"kind": "base", "backbone": "esmc_6b", "path": str(work_dir / "esmc6b")}
            tool._on_proc_finished(0, tool_mod._PROC_NORMAL_EXIT)
            assert "ESMC-6B" in tool.status_label.text()

        # Programmatic HF LoRA download launches `python -u -m esm_msr.downloads lora ...` and auto-selects checkpoint
        dl_lora_dir = work_dir / "downloaded_lora"
        dl_lora_dir.mkdir()
        dl_ckpt_file = dl_lora_dir / "lora_seed1.safetensors"
        dl_ckpt_file.write_bytes(b"fake_safetensors")
        (dl_lora_dir / "hparams.yaml").write_text("backbone: esm3_sm_open_v0\nlora_alpha_wt: 4\nlora_alpha_mt: 16\n", encoding="utf-8")
        with patch.object(tool_mod, "QProcess", _FakeProc):
            ok_dl_lora = tool.start_hf_lora_download(
                repo_id="sareeves96/esm-msr",
                seed_filename="lora_seed1.safetensors",
                all_seeds=True,
                local_dir=str(dl_lora_dir),
            )
            assert ok_dl_lora
            _prog_dll, args_dll, _wd_dll, _py_dll = started_calls[-1]
            assert args_dll[:4] == ["-u", "-m", "esm_msr.downloads", "lora"]
            assert "--repo_id" in args_dll and args_dll[args_dll.index("--repo_id") + 1] == "sareeves96/esm-msr"
            assert "--all_seeds" in args_dll
            tool._last_download_result = {"kind": "lora", "checkpoint_path": str(dl_ckpt_file)}
            tool._on_proc_finished(0, tool_mod._PROC_NORMAL_EXIT)
            assert os.path.normpath(tool.checkpoint_path_edit.text()) == os.path.normpath(str(dl_ckpt_file))

        # _HFLoRADownloadDialog offscreen test: populates bundles/seeds and reveals 'Use Existing' when file exists
        mock_groups = [
            {
                "repo_id": "sareeves96/esm-msr",
                "subfolder": "",
                "label": "sareeves96/esm-msr — Root (3 seeds)",
                "seeds": ["lora_seed1.safetensors", "lora_seed2.safetensors", "lora_seed3.safetensors"],
                "has_hparams": True,
                "has_readme": True,
                "default_local_subdir": "esm-msr",
            }
        ]
        with patch.object(tool_mod, "fetch_hf_lora_catalog", return_value=(mock_groups, None)):
            dlg = tool_mod._HFLoRADownloadDialog(base_repo_path=str(work_dir), auto_fetch=True)
            assert dlg.bundle_combo.count() == 1
            assert dlg.seed_combo.count() == 3
            assert dlg.seed_combo.currentData() == "lora_seed1.safetensors"
            assert dlg.use_existing_button.isHidden()
            dlg.dest_dir_edit.setText(str(dl_lora_dir))
            app.processEvents()
            assert not dlg.use_existing_button.isHidden()
            assert os.path.normpath(dlg.existing_checkpoint_path) == os.path.normpath(str(dl_ckpt_file))
            dlg.close()

        # Restore local checkpoint before viz tests
        tool.checkpoint_path_edit.setText(str(local_ckpt))

        # ---- Load synthetic CSVs & exercise Singles, Epistasis, Palettes, Top-M Pairs, Table, Exports ----
        # (a) --skip_reverse CSV auto-falls back cleanly
        tool.display_mode_combo.setCurrentText("MT epistasis")
        assert tool._load_csv_file(str(fx["skip_reverse"]))
        assert tool.display_mode_combo.currentText() == "Singles"
        assert tool.radio_wt_lora.isChecked()
        assert not tool.radio_dual_view.isEnabled()

        # (b) Edge CSV
        assert tool._load_csv_file(str(fx["edge"]))
        assert tool.all_singles_scores[("A", (-2, ""), "V")] == 0.0

        # (c) Full CSV -> Singles with PRGn palette + custom range + backbone + nearby (preserves user selection)
        tool.display_mode_combo.setCurrentText("Singles")
        pidx = tool.palette_combobox.findData("purple_white_green")
        assert pidx >= 0
        tool.palette_combobox.setCurrentIndex(pidx)
        tool.auto_range_checkbox.setChecked(False)
        tool.range_min_spinbox.setValue(-2.5)
        tool.range_max_spinbox.setValue(2.5)
        tool.color_backbone_checkbox.setChecked(True)
        tool.show_nearby_checkbox.setChecked(True)
        tool.nearby_distance_spinbox.setValue(5.0)
        run(session, f"select #{wt_model.id_string}/B:12")
        before_sel_count = len(selected_atoms(session))
        assert before_sel_count > 0

        assert tool._load_csv_file(str(fx["full"]))
        assert len(selected_atoms(session)) == before_sel_count
        assert len(tool.mutated_model_id_strings) == 1
        assert tool.viz_model_combobox.count() == 1
        clone = next(m for m in session.models.list(type=Structure) if m.id_string == tool.mutated_model_id_strings[0])
        clone_map = {(r.chain_id, r.number, r.insertion_code.strip()): r.name for r in clone.residues}
        assert clone_map[("A", -2, "")] == "VAL"
        assert clone_map[("A", 15, "A")] == "LYS"

        # Verify programmatic heatmap & pair card exports from GUI tool
        hm_out = work_dir / "gui_export_hm.png"
        card_out = work_dir / "gui_export_card.png"
        assert Path(tool.export_heatmap(str(hm_out))).is_file()
        assert Path(tool.export_pair_card(str(card_out))).is_file()
        tool.auto_range_checkbox.setChecked(True)

        # (d) Top-M Ranked Pairs on unified two-stage CSV!
        tool.tabs.setCurrentIndex(1)
        tool.display_mode_combo.setCurrentText("Top-M Ranked Pairs")
        tool.top_m_pairs_spinbox.setValue(5)
        tool.top_m_disjoint_checkbox.setChecked(True)
        app.processEvents()
        assert tool.top_m_group.isVisible()
        assert tool._load_csv_file(str(fx["two_stage"]))
        app.processEvents()

        # 3 disjoint pairs rendered: A-2V:E15AK, V15I:G16A, L14I:W17F
        assert len(tool.current_ranked_pairs) == 3
        assert len(tool.mutated_model_id_strings) == 3
        assert tool.viz_model_combobox.count() == 1  # Clones hidden from combobox!

        pbgs_topm = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Ranked Pairs" in pbgs_topm
        assert len(pbgs_topm["ESM-MSR Ranked Pairs"].pseudobonds) == 3
        assert "User Custom Bonds" in pbgs_topm and len(pbgs_topm["User Custom Bonds"].pseudobonds) == 1

        leg_models = [m for m in session.models.list() if str(getattr(m, "name", "")).startswith("esm_msr_leg_")]
        assert len(leg_models) == 4  # hdr + 3 pairs

        # Ranked Results table checks: row 0 is #1 (ascending sort!), filter works, row click selects residues
        assert tool.results_table.rowCount() == 3
        assert tool.results_table.item(0, 0).text() == "#1", f"Expected #1 first, got {tool.results_table.item(0, 0).text()!r}"
        tool._on_results_row_clicked(0, 0)
        app.processEvents()
        assert tool.isolate_pair_button.isEnabled()
        sel_after_click = selected_atoms(session)
        assert sel_after_click is not None and len(sel_after_click) > 0

        # Filter table to "G16A" -> 1 row; clear -> 3 rows; switch View -> All Singles -> 6 rows
        tool.results_filter_edit.setText("G16A")
        app.processEvents()
        assert tool.results_table.rowCount() == 1
        tool.results_filter_edit.setText("")
        tool.results_view_combo.setCurrentText("All Singles")
        app.processEvents()
        assert tool.results_table.rowCount() == 6
        tool.results_view_combo.setCurrentText("Auto")
        app.processEvents()
        assert tool.results_table.rowCount() == 3

        # Isolate Pair #1 -> hides other pair clones & legend rows; Show All -> restores all
        assert tool.isolate_pair_rank(1)
        leg_vis = {m.name: m.display for m in session.models.list() if str(getattr(m, "name", "")).startswith("esm_msr_leg_")}
        assert leg_vis["esm_msr_leg_hdr"] is True and leg_vis["esm_msr_leg_1"] is True
        assert leg_vis["esm_msr_leg_2"] is False and leg_vis["esm_msr_leg_3"] is False
        assert tool.show_all_pairs()
        leg_vis_all = {m.name: m.display for m in session.models.list() if str(getattr(m, "name", "")).startswith("esm_msr_leg_")}
        assert all(leg_vis_all.values())

        # (d2) Top-M Ranked Pairs on unified two-stage TRIPLES CSV (k=3): 3 mutated sites & k-1=2 MST pseudobonds each!
        assert tool._load_csv_file(str(fx["two_stage_triples"]))
        app.processEvents()
        assert len(tool.current_ranked_pairs) == 2  # A-2V:V15I:E15AK and L14I:G16A:W17F (disjoint)
        assert [p.n_mut for p in tool.current_ranked_pairs] == [3, 3]
        assert "triples" in tool.csv_label.text().lower()
        pbgs_tri = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Ranked Pairs" in pbgs_tri
        # Each 3-mutant draws k-1 = 2 MST C-alpha pseudobonds -> 2 * 2 = 4 total
        assert len(pbgs_tri["ESM-MSR Ranked Pairs"].pseudobonds) == 4
        # Verify clone #1 mutated all 3 target sites (ALA-2->VAL, VAL15->ILE, GLU15A->LYS)
        tri_clone_1 = next(
            m for m in session.models.list(type=Structure) if m.id_string == tool.mutated_model_id_strings[0]
        )
        tri_cmap = {(r.chain_id, r.number, r.insertion_code.strip()): r.name for r in tri_clone_1.residues}
        assert tri_cmap[("A", -2, "")] == "VAL"
        assert tri_cmap[("A", 15, "")] == "ILE"
        assert tri_cmap[("A", 15, "A")] == "LYS"
        # Ranked Results table shows '+' multi-mutant notation and row click selects all 3 residues
        assert tool.results_table.rowCount() == 2
        assert "A-2V + V15I + E15AK" in tool.results_table.item(0, 1).text()
        tool._on_results_row_clicked(0, 0)
        app.processEvents()
        sel_tri_res = {(a.residue.chain_id, a.residue.number, a.residue.insertion_code.strip()) for a in selected_atoms(session)}
        assert {("A", -2, ""), ("A", 15, ""), ("A", 15, "A")}.issubset(sel_tri_res)
        # Isolate Pair #1 hides triple #2's 2 MST connectors and keeps triple #1's 2 connectors; Show All restores all 4
        assert tool.isolate_pair_rank(1)
        vis_pbs = [pb for pb in pbgs_tri["ESM-MSR Ranked Pairs"].pseudobonds if pb.display]
        assert len(vis_pbs) == 2
        assert tool.show_all_pairs()
        vis_pbs_all = [pb for pb in pbgs_tri["ESM-MSR Ranked Pairs"].pseudobonds if pb.display]
        assert len(vis_pbs_all) == 4
        tri_card_gui = work_dir / "gui_triples_card.png"
        assert Path(tool.export_pair_card(str(tri_card_gui))).is_file()

        # (e) MT epistasis & WT epistasis modes (using Viridis palette)
        tool.display_mode_combo.setCurrentText("MT epistasis")
        tool.show_nearby_checkbox.setChecked(False)
        tool.pos_threshold_spinbox.setValue(0.0)
        tool.neg_threshold_spinbox.setValue(0.0)
        assert tool._load_csv_file(str(fx["full"]))
        pbgs = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" in pbgs and len(pbgs["ESM-MSR Epistasis"].pseudobonds) >= 2
        assert "ESM-MSR Ranked Pairs" not in pbgs
        assert "User Custom Bonds" in pbgs and len(pbgs["User Custom Bonds"].pseudobonds) == 1

        tool.display_mode_combo.setCurrentText("WT epistasis")
        tool.mut_color_edit.setText("#00aa88")
        QTest.mouseClick(tool.update_viz_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        pbgs_wt = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" in pbgs_wt and len(pbgs_wt["ESM-MSR Epistasis"].pseudobonds) == 1
        tool.mut_color_edit.setText("")

        # (e2) Higher-order MT epistasis & WT epistasis (k=3 triples): multi-layer packing + k-1 MST pseudobonds!
        tool.display_mode_combo.setCurrentText("MT epistasis")
        tool.epi_max_edges.setValue(1)
        tool.pos_threshold_spinbox.setValue(0.0)
        tool.neg_threshold_spinbox.setValue(0.0)
        assert tool._load_csv_file(str(fx["two_stage_triples"]))
        app.processEvents()
        assert tool.display_mode_combo.currentText() == "MT epistasis"
        assert tool.results_table.rowCount() == 3  # Ranked Results shows all 3 triples in Auto view
        # Disjoint #1 (A-2V:V15I:E15AK) & #3 (L14I:G16A:W17F) fit into 1 clone layer with 2 * (3-1) = 4 MST edges!
        assert len(tool.mutated_model_id_strings) == 1
        epi_clone_tri = next(
            m for m in session.models.list(type=Structure) if m.id_string == tool.mutated_model_id_strings[0]
        )
        ec_map = {(r.chain_id, r.number, r.insertion_code.strip()): r.name for r in epi_clone_tri.residues}
        assert ec_map[("A", -2, "")] == "VAL" and ec_map[("A", 15, "")] == "ILE" and ec_map[("A", 15, "A")] == "LYS"
        assert ec_map[("A", 14, "")] == "ILE" and ec_map[("A", 16, "")] == "ALA" and ec_map[("A", 17, "")] == "PHE"
        pbgs_tri_epi = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" in pbgs_tri_epi and len(pbgs_tri_epi["ESM-MSR Epistasis"].pseudobonds) == 4
        assert "MST edge(s)" in tool.status_label.text()

        # Conflict packing on higher-order MT epistasis: overlapping triple mutating -2 -> ILE (vs VAL) forces 2nd clone layer!
        conflict_tri_csv = work_dir / "conflict_triples_epi.csv"
        conflict_tri_csv.write_text(
            "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred\n"
            f"{fx['pdb']},edge,A,A-2G,-0.2,-0.2,-0.2,0.0\n"
            f"{fx['pdb']},edge,A,L14A,-1.0,-1.0,-1.0,0.0\n"
            f"{fx['pdb']},edge,A,E15AA,-0.8,-0.8,-0.8,0.0\n"
            f"{fx['pdb']},edge,A,A-2V:V15I:E15AK,2.0,3.6,2.8,0.80\n"
            f"{fx['pdb']},edge,A,A-2I:L14I:G16A,1.5,2.9,2.2,0.70\n"
            f"{fx['pdb']},edge,A,A-2G:L14A:E15AA,-2.0,-0.8,-1.4,0.60\n",
            encoding="utf-8",
        )
        tool.epi_max_edges.setValue(2)
        assert tool._load_csv_file(str(conflict_tri_csv))
        app.processEvents()
        assert len(tool.mutated_model_id_strings) == 2  # A-2V and A-2I conflict at pos -2 -> 2 clone layers!
        pbgs_conf = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert len(pbgs_conf["ESM-MSR Epistasis"].pseudobonds) == 4  # 2 triples x 2 MST edges each

        # WT epistasis on Ala/Gly triple truncation (A-2G:L14A:E15AA -> all 3 sites are X->A or A->G!)
        tool.display_mode_combo.setCurrentText("WT epistasis")
        QTest.mouseClick(tool.update_viz_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        pbgs_wt_tri = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" in pbgs_wt_tri and len(pbgs_wt_tri["ESM-MSR Epistasis"].pseudobonds) == 2
        assert "MST edge(s)" in tool.status_label.text()
        tool.epi_max_edges.setValue(1)

        # (e3) Tab 2 Visualization of Original-WT Compound Backbone CSV (fixed A-2V):
        # Singles projection + Top-M disjoint pairs + MT epistasis hub radiating >1 edge from fixed A-2V!
        bb_wt_csv = work_dir / "bb_wt_compound_viz.csv"
        bb_wt_csv.write_text(
            "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,dist,backbone_mutation,backbone_ref\n"
            f"{fx['pdb']},edge,A,A-2V:L14I,2.0,3.2,2.6,0.60,4.5,A-2V,wt\n"
            f"{fx['pdb']},edge,A,A-2V:V15I,1.8,2.8,2.3,0.50,5.0,A-2V,wt\n"
            f"{fx['pdb']},edge,A,A-2V:E15AK,1.6,2.4,2.0,0.40,6.2,A-2V,wt\n",
            encoding="utf-8",
        )
        tool.display_mode_combo.setCurrentText("Singles")
        assert tool._load_csv_file(str(bb_wt_csv))
        app.processEvents()
        assert "Fixed: A-2V (compound vs WT)" in tool.csv_label.text()
        assert tool.last_parsed_csv.singles_projected_from_compound is True
        assert tool.last_parsed_csv.n_singles == 3
        bb_hm_out = work_dir / "bb_wt_gui_hm.png"
        assert Path(tool.export_heatmap(str(bb_hm_out))).is_file()

        tool.display_mode_combo.setCurrentText("Top-M Ranked Pairs")
        tool.top_m_disjoint_checkbox.setChecked(True)
        tool.top_m_pairs_spinbox.setValue(5)
        QTest.mouseClick(tool.update_viz_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        # All 3 pairs share fixed A-2V but have distinct additional sites -> all 3 rendered!
        assert len(tool.current_ranked_pairs) == 3

        tool.display_mode_combo.setCurrentText("MT epistasis")
        tool.epi_max_edges.setValue(1)
        tool.pos_threshold_spinbox.setValue(0.0)
        tool.neg_threshold_spinbox.setValue(0.0)
        QTest.mouseClick(tool.update_viz_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        # Fixed pos -2 excluded from max_edges=1 cap -> all 3 interactions radiating from A-2V are drawn!
        pbgs_bb_epi = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" in pbgs_bb_epi and len(pbgs_bb_epi["ESM-MSR Epistasis"].pseudobonds) == 3

        # (f) Chain mismatch retains loaded_csv_path
        tool.display_mode_combo.setCurrentText("Singles")
        tool.viz_chain_id_combobox.setCurrentText("Z")
        assert not tool._load_csv_file(str(fx["full"]))
        assert tool.loaded_csv_path == str(fx["full"])
        assert tool.update_viz_button.isEnabled()
        tool.viz_chain_id_combobox.setCurrentText("B")
        QTest.mouseClick(tool.update_viz_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert "Chain B" in tool.csv_label.text()

        # (g) Reset / Clear Viz cleans clones, ESM-MSR pbonds, and 2D legends while keeping user pbonds!
        tool.viz_chain_id_combobox.setCurrentText("A")
        tool.display_mode_combo.setCurrentText("Top-M Ranked Pairs")
        assert tool._load_csv_file(str(fx["two_stage"]))
        QTest.mouseClick(tool.reset_viz_button, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert tool.mutated_model_id_strings == []
        pbgs_after_reset = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" not in pbgs_after_reset
        assert "ESM-MSR Ranked Pairs" not in pbgs_after_reset
        assert "User Custom Bonds" in pbgs_after_reset and len(pbgs_after_reset["User Custom Bonds"].pseudobonds) == 1
        assert not [m for m in session.models.list() if str(getattr(m, "name", "")).startswith("esm_msr_leg_")]

        # (h) Lifecycle delete() cleans ESM-MSR legends & pbonds and unregisters triggers
        assert tool._load_csv_file(str(fx["two_stage"]))
        tool.delete()
        assert tool._closing is True
        assert tool._models_added_handler is None
        assert tool._models_removed_handler is None
        assert not [m for m in session.models.list() if str(getattr(m, "name", "")).startswith("esm_msr_leg_")]
        pbgs_after_del = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Ranked Pairs" not in pbgs_after_del
        assert "User Custom Bonds" in pbgs_after_del

        # (i) Headless CLI handler functions (all 5 non-GUI handlers: load, visualize, pairs, heatmap, reset)
        commands_mod.cmd_esm_msr_reset(session)
        assert commands_mod.cmd_esm_msr_load(session, str(fx["two_stage_triples"]), model=[wt_model], chain="A", mode="MT epistasis")
        pbgs_cli_tri = {g.name: g for g in session.models.list(type=PseudobondGroup)}
        assert "ESM-MSR Epistasis" in pbgs_cli_tri and len(pbgs_cli_tri["ESM-MSR Epistasis"].pseudobonds) >= 4
        commands_mod.cmd_esm_msr_reset(session)
        assert commands_mod.cmd_esm_msr_load(session, str(fx["two_stage"]), model=[wt_model], chain="A", mode="Singles")
        assert commands_mod.cmd_esm_msr_visualize(
            session, mode="Singles", palette="purple_white_green", minScore=-2.0, maxScore=2.0
        )
        cli_pairs = commands_mod.cmd_esm_msr_pairs(
            session, str(fx["two_stage"]), model=[wt_model], chain="A", topM=3,
            sortBy="combined_pred", diverse=True, connectors="dashed", labels=True, legend=True, isolate=1,
        )
        assert len(cli_pairs) == 3
        cli_triples = commands_mod.cmd_esm_msr_pairs(
            session, str(fx["two_stage_triples"]), model=[wt_model], chain="A", topM=2,
            sortBy="combined_pred", diverse=False, connectors="dashed", labels=True, legend=True,
        )
        assert len(cli_triples) == 2 and all(t.n_mut == 3 for t in cli_triples)
        cli_hm = work_dir / "cli_hm.png"
        assert Path(
            commands_mod.cmd_esm_msr_heatmap(session, str(fx["two_stage"]), str(cli_hm), chain="A", palette="cividis")
        ).is_file()
        commands_mod.cmd_esm_msr_reset(session)
        assert not [m for m in session.models.list() if str(getattr(m, "name", "")).startswith("esm_msr_leg_")]

        # (j) Real PDB + CSV smoke tests (if available in parent workspace)
        real_root = _REPO_ROOT.parent
        csn4_pdb = real_root / "ProteinGym" / "ProteinGym_AF2_structures" / "CSN4_MOUSE.pdb"
        csn4_csv = real_root / "final_pgym_comb_sigma0.5" / "FINAL_p0" / "s1" / "CSN4_MOUSE_Tsuboyama_2023_1UFM.csv"
        if csn4_pdb.is_file() and csn4_csv.is_file():
            run(session, "close all")
            m_csn4 = run(session, f'open "{csn4_pdb}"')[0]
            assert commands_mod.cmd_esm_msr_load(session, str(csn4_csv), model=[m_csn4], chain="A", mode="Singles")
            render_csn4 = work_dir / "csn4_singles.png"
            run(session, f'view; save "{render_csn4}" width 320 height 240')
            arr = np.array(Image.open(render_csn4))
            assert len(np.unique(arr.reshape(-1, arr.shape[-1]), axis=0)) > 50

        print("CHIMERAX_INTEGRATION_SUITE_PASSED")
    finally:
        tool_mod.MainToolWindow = orig_mtw
        if old_xdg is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = old_xdg
        shutil.rmtree(work_dir, ignore_errors=True)


def test_chimerax_offscreen_end_to_end():
    """Invoke ChimeraX --offscreen headlessly to run the full ChimeraX+PyQt6 integration suite."""
    chimerax_bin = shutil.which("chimerax")
    assert chimerax_bin is not None, "chimerax executable not found on PATH"

    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["QT_QPA_PLATFORM"] = "offscreen"

    proc = subprocess.run(
        [chimerax_bin, "--offscreen", "--exit", "--script", str(Path(__file__).resolve())],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"ChimeraX exited with {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CHIMERAX_INTEGRATION_SUITE_PASSED" in proc.stdout, f"Missing PASS marker\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_isolated_wheel_install_and_native_cli_commands(tmp_path):
    """Build & install v0.6.0 wheel into an isolated HOME with zero PyPI deps and run native `esm_msr` CLI."""
    chimerax_bin = shutil.which("chimerax")
    assert chimerax_bin is not None, "chimerax executable not found on PATH"

    fx = generate_synthetic_fixtures(tmp_path / "fx")
    bundle_copy = tmp_path / "bundle_src"
    shutil.copytree(_BUNDLE_ROOT, bundle_copy, ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"))

    iso_home = tmp_path / "iso_home"
    iso_home.mkdir()
    env = os.environ.copy()
    env["HOME"] = str(iso_home)
    env["XDG_CONFIG_HOME"] = str(iso_home / ".config")
    env["XDG_DATA_HOME"] = str(iso_home / ".local" / "share")
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["QT_QPA_PLATFORM"] = "offscreen"

    # 1. Build + install wheel cleanly into isolated HOME (no noDeps flag and no pandas symlink!)
    p_inst = subprocess.run(
        [
            chimerax_bin, "--nogui", "--exit", "--cmd",
            f'devel install "{bundle_copy}" user true',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p_inst.returncode == 0, f"devel install failed:\n{p_inst.stdout}\n{p_inst.stderr}"
    wheels = list((bundle_copy / "dist").glob("chimerax_esm_msr-0.6.0-*.whl"))
    assert len(wheels) == 1, f"Expected v0.6.0 wheel, got {wheels}"

    # Verify zero third-party pandas/numpy wheels were pulled into ChimeraX user site-packages
    # and combinatorial_screen.py was packaged alongside fast_doubles.py inside the wheel.
    import zipfile
    with zipfile.ZipFile(wheels[0]) as zf:
        wnames = set(zf.namelist())
        assert any(n.endswith("/fast_doubles.py") for n in wnames)
        assert any(n.endswith("/combinatorial_screen.py") for n in wnames)
        assert any(n.endswith("/backbone_screen.py") for n in wnames)
        assert any(n.endswith("/model_worker.py") for n in wnames)
    for iso_sp in (iso_home / ".local" / "share" / "ChimeraX").glob("*/lib/python*/site-packages"):
        assert not list(iso_sp.glob("pandas*")), f"Unexpected pandas installed in {iso_sp}"
        assert not list(iso_sp.glob("numpy*")), f"Unexpected numpy installed in {iso_sp}"

    # 2. Execute native ChimeraX CLI commands end-to-end in a fresh --offscreen session
    cli_hm = tmp_path / "native_cli_heatmap.png"
    cli_render = tmp_path / "native_cli_pairs.png"
    cmds = (
        f'open "{fx["pdb"]}"; '
        f'esm_msr load "{fx["two_stage"]}" chain A mode Singles; '
        f'esm_msr visualize mode Singles palette purple_white_green minScore -2.0 maxScore 2.0; '
        f'esm_msr pairs "{fx["two_stage"]}" chain A topM 3 sortBy combined_pred diverse true connectors dashed labels true legend true; '
        f'view; save "{cli_render}" width 400 height 300; '
        f'esm_msr heatmap "{fx["two_stage"]}" "{cli_hm}" chain A palette purple_white_green; '
        f'esm_msr reset'
    )
    p_cli = subprocess.run(
        [chimerax_bin, "--offscreen", "--exit", "--cmd", cmds],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p_cli.returncode == 0, f"Native CLI run failed:\n{p_cli.stdout}\n{p_cli.stderr}"
    assert "Unknown command" not in p_cli.stdout and "Unknown command" not in p_cli.stderr
    assert cli_hm.is_file() and cli_hm.stat().st_size > 2000
    assert cli_render.is_file() and cli_render.stat().st_size > 2000


def test_retest_audit_regressions(tmp_path):
    """Regression coverage for caching, parsing, heatmap, CLI, helper fallback, and Windows cp1252 fixes."""
    import io
    import json
    from types import SimpleNamespace
    import pytest

    parsing, fast_doubles, heatmap = _load_pure_modules()
    model_worker = _load_submodule("model_worker")
    combinatorial_screen = _load_submodule("combinatorial_screen")
    backbone_screen = _load_submodule("backbone_screen")

    # 1. Original-WT compound two-stage CSV: projected singles must NOT trigger false NaN multi warnings
    bb_wt_csv = tmp_path / "bb_wt_two_stage.csv"
    bb_wt_csv.write_text(
        "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,backbone_mutation,backbone_ref\n"
        "p.pdb,1pga,A,M1A:T2A,-0.5,,,,M1A,wt\n"
        "p.pdb,1pga,A,M1A:Y3F,-0.2,,,,M1A,wt\n"
        "p.pdb,1pga,A,M1A:T2A:Y3F,-0.7,-0.3,-0.5,0.2,M1A,wt\n",
        encoding="utf-8",
    )
    parsed_bb = parsing.parse_esm_msr_csv(str(bb_wt_csv), mode="Top-M Ranked Pairs", target_chain="A")
    assert parsed_bb.ok
    assert parsed_bb.singles_projected_from_compound is True
    assert parsed_bb.n_singles == 2 and parsed_bb.n_multis == 1
    assert not any("NaN/Inf" in w for w in parsed_bb.warnings), f"Unexpected NaN warning: {parsed_bb.warnings}"

    # 2. Narrow targeted heatmap with Fixed backbone subtitle wraps without clipping error
    hm_path = tmp_path / "narrow_bb_hm.png"
    out_hm = heatmap.export_mutational_heatmap(parsed_bb, str(hm_path), chain="A")
    assert Path(out_hm).is_file() and Path(out_hm).stat().st_size > 2000

    # 3. model_worker caching regressions (structure_encoder in struct_key, _drop_model_only clears _struct_cache,
    #    failed RAM restore / offload drops zombie model, serve_loop work_root & shutdown without duplicate status)
    sess = model_worker.ModelCacheSession(str(_REPO_ROOT), emit_events=False)
    try:
        dummy_pdb = tmp_path / "mini.pdb"
        dummy_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n", encoding="utf-8")

        class _FakeTensor:
            def __init__(self, val):
                self.val = val
            def detach(self):
                return self
            def cpu(self):
                return self
            def to(self, _dev):
                return self
            def clone(self):
                return _FakeTensor(self.val)

        def _fake_prep(m, *_args, **_kw):
            st = _FakeTensor("struct") if getattr(m, "structure_encoder", None) is not None else None
            return _FakeTensor("seq"), _FakeTensor("coords"), _FakeTensor("plddt"), st, "A"

        k1, r1 = sess._get_preprocessed_structure(
            _fake_prep, SimpleNamespace(structure_encoder=None), str(dummy_pdb), "A", "cpu", None,
            eff_backbone="esm3_sm_open_v0", dtype_str="float32",
        )
        k2, r2 = sess._get_preprocessed_structure(
            _fake_prep, SimpleNamespace(structure_encoder=object()), str(dummy_pdb), "A", "cpu", None,
            eff_backbone="esm3_sm_open_v0", dtype_str="float32",
        )
        assert k1 != k2 and r1[3] is None and r2[3] is not None
        assert len(sess._struct_cache) == 2

        # _drop_model_only must clear _struct_cache as well as _wt_output_cache
        sess._model = object()
        sess._drop_model_only()
        assert len(sess._struct_cache) == 0

        # Failed offload_to_cpu must drop model rather than leave split-device zombie
        class _FailToCpu:
            def to(self, dev):
                raise RuntimeError(f"boom {dev}")

        sess._model = _FailToCpu()
        sess._model_key = ("k",)
        sess._meta = {"backbone": "esm3_sm_open_v0", "device": "cuda", "device_type": "cuda"}
        sess._offloaded = False
        with pytest.raises(RuntimeError):
            sess.offload_to_cpu()
        assert sess._model is None and sess._model_key is None and sess._offloaded is False
    finally:
        sess.close()

    # serve_loop emits work_root in ready and does NOT emit duplicate trailing status after shutdown_ack
    fake_in = io.StringIO('{"cmd":"ping"}\r\n{"cmd":"shutdown"}\r\n')
    cap = io.StringIO()
    orig_stdout = sys.stdout
    sys.stdout = cap
    try:
        rc = model_worker.serve_loop(str(_REPO_ROOT), in_stream=fake_in)
    finally:
        sys.stdout = orig_stdout
    assert rc == 0
    evs = [
        json.loads(ln.split(model_worker.WORKER_EVENT_PREFIX, 1)[1].strip())
        for ln in cap.getvalue().splitlines()
        if model_worker.WORKER_EVENT_PREFIX in ln
    ]
    assert [e["event"] for e in evs] == ["ready", "pong", "status", "shutdown_ack"]
    assert evs[0].get("work_root") and not os.path.exists(evs[0]["work_root"])

    # 4. Windows cp1252 ASCII fallback in _safe_print across all 4 runner scripts
    class _CP1252(io.StringIO):
        encoding = "cp1252"
        def write(self, s):
            s.encode("cp1252")
            return super().write(s)

    msg = "ΔΔG +1.0 | ΔRank +2 | α=4.0 | Dist 3.5 Å | A → B ≤ 5 ≥ 1"
    for mod in (fast_doubles, combinatorial_screen, backbone_screen, model_worker):
        buf = _CP1252()
        sys.stdout = buf
        try:
            mod._safe_print(msg)
        finally:
            sys.stdout = orig_stdout
        out_txt = buf.getvalue()
        assert "ddG" in out_txt and "dRank" in out_txt and "??" not in out_txt


# Allow running directly via `chimerax --offscreen --exit --script test_chimerax_esm_msr.py`
if "session" in globals():
    run_chimerax_integration_suite(globals()["session"])
