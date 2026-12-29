"""Permanent ChimeraX-ESM-MSR stress-hardening regression tests.

Covers all blundering-user, cross-platform, subprocess, and 3D/2D visualization edge cases:
- Windows backslash normalization (chimerax_path)
- fast_doubles.py Windows cp1252 safe ASCII fallback, ENDMDL NMR stop, HETATM MSE coords, negative --screen_residues
- Doubles-only CSV loading & auto-fallback to Top-M Ranked Pairs, 3+ site warning, numeric chain IDs, hf:// backbone inference
- Compact heatmap inch margins, singular position label, swapped manual range auto-swap, default .png extension
- Real ChimeraX --offscreen tests:
  * Auto-creating missing output CSV parent directories
  * Browsing Base Repo Dir preserves valid existing Python Env & auto-ascends from ChimeraX-ESM_MSR/
  * Base Model auto-switching to Auto (from checkpoint) on checkpoint selection mismatch
  * Negative --screen_residues=-2,15A argv formatting & PYTHONUTF8=1 in subprocess env
  * Water/ligand-only chain rejection upfront
  * Real unmocked QProcess failure UX (auto-expanding Log Console + error line in status)
  * Real unmocked QProcess STOP cancellation (no false ProcessError.Crashed red status)
  * ColorKeyModel cleanup on mode switch & Reset, isolate_pair_button & pair_clone_map reset
  * Unrelated second open structure (#2) preserved while NMR sibling submodels (#1.2/#1.3) hide & restore
  * Unchecking Hide checkboxes restores visible transparency
  * Glycine mutant (L14G) CA sphere visibility in Singles
  * Structure-vs-CSV mismatch warning (0 matched residues)
  * Doubles-only CSV full visualization in Top-M Ranked Pairs & MT epistasis
  * Spaced-path bundle wheel build + toolshed install
"""
from __future__ import annotations

import importlib.util
import json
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

_BUNDLE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BUNDLE_ROOT.parent
_SRC_DIR = _BUNDLE_ROOT / "src"

for _ver in ("1.11", "1.10", "1.9"):
    _usp = Path.home() / ".local" / "share" / "ChimeraX" / _ver / "lib" / "python3.11" / "site-packages"
    if _usp.is_dir() and str(_usp) not in sys.path:
        sys.path.append(str(_usp))

import pandas as pd


def _load_pure_modules():
    pkg_name = "_cx_stress_pure_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_SRC_DIR)]
        sys.modules[pkg_name] = pkg
    mods = {}
    for name in ("parsing", "fast_doubles", "heatmap"):
        full = f"{pkg_name}.{name}"
        spec = importlib.util.spec_from_file_location(full, _SRC_DIR / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        spec.loader.exec_module(m)
        mods[name] = m
    return mods["parsing"], mods["fast_doubles"], mods["heatmap"]


def _load_bundle_modules():
    pkg_name = "_cx_stress_full_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_SRC_DIR)]
        sys.modules[pkg_name] = pkg
    mods = {}
    for name in ("parsing", "heatmap", "commands", "tool"):
        full = f"{pkg_name}.{name}"
        spec = importlib.util.spec_from_file_location(full, _SRC_DIR / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        spec.loader.exec_module(m)
        mods[name] = m
    return mods["parsing"], mods["heatmap"], mods["commands"], mods["tool"]


def test_windows_paths_fast_doubles_cp1252_endmdl_mse_and_neg_flag(tmp_path):
    """Verify Windows cp1252 safe print, ENDMDL stop, HETATM MSE coords, and negative --screen_residues."""
    _, fast_doubles, _ = _load_pure_modules()

    # 1. chimerax_path pure-string check via source-level import helper
    # (commands.py imports chimerax only when available; check regex/function directly)
    cmd_text = (_SRC_DIR / "commands.py").read_text(encoding="utf-8")
    assert "def chimerax_path(" in cmd_text

    # 2. _print_top_summary under strict Windows cp1252 stdout encoding
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    p_cp = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.reconfigure(encoding='cp1252'); "
            f"import importlib.util, pandas as pd; "
            f"spec = importlib.util.spec_from_file_location('fd', r'{_SRC_DIR / 'fast_doubles.py'}'); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "df = pd.DataFrame({'full_rank':[1],'mut_type_pdb':['A1V:G2A'],'combined_pred':[1.2],"
            "'stage1_additive_pred':[1.0],'epi_pred':[0.2],'rank_change':[0],'dist':[5.4]}); "
            "m._print_top_summary(df)",
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_cp.returncode == 0, f"cp1252 failed:\n{p_cp.stderr}\n{p_cp.stdout}"
    data_line = p_cp.stdout.strip().splitlines()[-1].split()
    assert data_line[-2] == "0", f"Zero rank_change should display '0', got {data_line[-2]!r}: {p_cp.stdout}"

    # 3. _read_pdb_heavy_atom_coords stops at ENDMDL and reads HETATM MSE
    nmr_mse_pdb = tmp_path / "nmr_mse.pdb"
    nmr_mse_pdb.write_text(
        "MODEL        1\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "HETATM    2  CA  MSE A   2       3.800   0.000   0.000  1.00 20.00           C\n"
        "HETATM    3  O   HOH A 101      99.000  99.000  99.000  1.00 20.00           O\n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      4  CA  ALA A   1      50.000  50.000  50.000  1.00 20.00           C\n"
        "ENDMDL\n"
        "END\n",
        encoding="utf-8",
    )
    coords = fast_doubles._read_pdb_heavy_atom_coords(str(nmr_mse_pdb), "A")
    assert (1, "") in coords and (2, "") in coords
    assert (101, "") not in coords
    # Must NOT include MODEL 2's 50,50,50 coordinate!
    assert len(coords[(1, "")]) == 1
    assert np.allclose(coords[(1, "")][0], [0.0, 0.0, 0.0])

    # 4. Negative --screen_residues forwarded with '=' syntax so argparse won't reject it
    recorded = []

    def _fake_run(cmd, cwd, env, stage_label):
        recorded.append(list(cmd))
        out_idx = cmd.index("--output_csv") + 1
        out_p = Path(cmd[out_idx])
        if "Stage 1" in stage_label:
            pd.DataFrame(
                {
                    "pdb_file": [str(nmr_mse_pdb)] * 2,
                    "code": ["t"] * 2,
                    "chain": ["A"] * 2,
                    "mut_type_pdb": ["A1V", "M2L"],
                    "wt_lora_pred": [1.5, 1.2],
                }
            ).to_csv(out_p, index=False)
        else:
            pd.DataFrame(
                {
                    "pdb_file": [str(nmr_mse_pdb)],
                    "code": ["t"],
                    "chain": ["A"],
                    "mut_type_pdb": ["A1V:M2L"],
                    "wt_lora_pred": [2.7],
                    "mt_lora_pred": [2.9],
                    "combined_pred": [2.8],
                    "epi_pred": [0.1],
                    "dist": [3.8],
                }
            ).to_csv(out_p, index=False)

    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "esm_msr").mkdir(parents=True)
    (fake_repo / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")

    with patch.object(fast_doubles, "_run_inference_stage", side_effect=_fake_run):
        rc = fast_doubles.main(
            [
                "--repo_dir", str(fake_repo),
                "--pdb_file", str(nmr_mse_pdb),
                "--code", "t",
                "--chain", "A",
                "--output_csv", str(tmp_path / "out.csv"),
                "--top_n", "1",
                "--zero_shot",
                "--screen_residues=-2,15A",
            ]
        )
    assert rc == 0
    assert "--screen_residues=-2,15A" in recorded[0]


def test_doubles_only_csv_higher_order_numeric_chain_hf_uri_and_env_scan(tmp_path):
    """Verify doubles-only CSV fallback, 3+-site warning, numeric chain '0', hf:// backbone inference, and msr_venv scan."""
    parsing, _, _ = _load_pure_modules()

    # 1. Doubles-only CSV with a numeric chain '0' and one 3-site row
    dbl_csv = tmp_path / "doubles_only_chain0.csv"
    dbl_csv.write_text(
        "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,dist\n"
        "p.pdb,4N6V,0,A1V:G2A,1.0,2.0,1.5,0.5,6.2\n"
        "p.pdb,4N6V,0,A1V:G2A:L3I,2.0,2.5,2.25,0.25,6.2\n",
        encoding="utf-8",
    )
    parsed = parsing.parse_esm_msr_csv(str(dbl_csv), mode="Singles", target_chain="0")
    assert parsed.ok, parsed.error
    assert parsed.n_singles == 0
    assert parsed.n_doubles == 1
    assert parsed.auto_fallback_mode == "Top-M Ranked Pairs"
    assert any("higher-order" in w.lower() for w in parsed.warnings)

    # 2. hf:// URI backbone inference & offline fallback catalog
    assert parsing.infer_backbone_from_hf_uri("hf://sareeves96/esm-msr/esmc-600m/lora_seed1.safetensors") == "esmc_600m"
    assert parsing.infer_backbone_from_hf_uri("hf://sareeves96/esm-msr/esmc-6b/lora_seed2.safetensors") == "esmc_6b"
    assert parsing.infer_backbone_from_hf_uri("hf://sareeves96/esm-msr/lora_seed1.safetensors") is None

    # 3. Repo-local msr_venv discovery & inspect_python_env_packages
    fake_repo = tmp_path / "esm_msr_repo"
    venv = fake_repo / "msr_venv"
    (venv / "bin").mkdir(parents=True)
    py_exe = venv / "bin" / "python"
    py_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    sp = venv / "lib" / "python3.11" / "site-packages"
    (sp / "torch").mkdir(parents=True)
    (sp / "esm").mkdir(parents=True)
    (sp / "esm_msr").mkdir(parents=True)

    assert parsing.inspect_python_env_packages(str(py_exe)) == (True, True, True)
    with patch.dict(os.environ, {"HOME": str(tmp_path / "empty_home")}, clear=False):
        os.environ.pop("CONDA_PREFIX", None)
        os.environ.pop("VIRTUAL_ENV", None)
        found = parsing.discover_python_environments(base_repo_path=str(fake_repo))
    assert any(Path(e.python_path).resolve() == py_exe.resolve() for e in found)


def test_heatmap_compact_margins_swapped_range_and_default_png_extension(tmp_path):
    """Verify 1-pos heatmap layout, swapped manual vmin/vmax auto-fix, and default .png extension."""
    from PIL import Image

    parsing, _, heatmap = _load_pure_modules()

    one_pos = tmp_path / "one_pos.csv"
    one_pos.write_text(
        "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,combined_pred\n"
        "p.pdb,x,A,A-2V,0.5,0.5\n"
        "p.pdb,x,A,A-2I,-0.8,-0.8\n",
        encoding="utf-8",
    )
    parsed = parsing.parse_esm_msr_csv(str(one_pos), target_chain="A")
    assert parsed.ok

    # Omitted extension -> appends .png; swapped vmin=3.0 > vmax=-3.0 -> auto-swaps without raising
    out_no_ext = tmp_path / "hm_no_ext"
    saved = heatmap.export_mutational_heatmap(parsed, str(out_no_ext), vmin=3.0, vmax=-3.0, dpi=100)
    assert saved.endswith(".png") and Path(saved).is_file()
    arr = np.array(Image.open(saved))
    assert arr.shape[0] > 150 and arr.shape[1] > 300

    # Verify SVG output contains top WT residue identity header & WT letter (both dense and auto-strided 1000-pos)
    svg_1 = tmp_path / "hm_wt_dense.svg"
    heatmap.export_mutational_heatmap(parsed, str(svg_1), dpi=100)
    svg_txt = svg_1.read_text(encoding="utf-8")
    assert "Wild-Type Residue" in svg_txt

    rows_1000 = ["pdb_file,code,chain,mut_type_pdb,wt_lora_pred,combined_pred"]
    for i in range(1, 1001):
        rows_1000.append(f"p.pdb,big,A,A{i}V,0.1,0.1")
    csv_1000 = tmp_path / "p1000.csv"
    csv_1000.write_text("\n".join(rows_1000) + "\n", encoding="utf-8")
    svg_1000 = tmp_path / "hm_wt_strided.svg"
    heatmap.export_mutational_heatmap(str(csv_1000), str(svg_1000), dpi=100)
    assert "at labeled positions" in svg_1000.read_text(encoding="utf-8")

    # Pair card omitted extension -> appends .png
    pair_csv = tmp_path / "pairs.csv"
    pair_csv.write_text(
        "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,dist\n"
        "p.pdb,x,A,A1V:G2A,1.0,2.0,1.5,0.5,5.0\n",
        encoding="utf-8",
    )
    pp = parsing.parse_esm_msr_csv(str(pair_csv), mode="Top-M Ranked Pairs", target_chain="A")
    pairs = parsing.select_top_m_pairs(pp, top_m=3)
    card_saved = heatmap.export_pair_legend_card(pairs, str(tmp_path / "card_no_ext"), dpi=100)
    assert card_saved.endswith(".png") and Path(card_saved).is_file()


# ---------------------------------------------------------------------------
# Real ChimeraX --offscreen stress-hardening integration suite
# ---------------------------------------------------------------------------

def run_chimerax_stress_suite(session) -> None:
    """Runs inside a real ChimeraX --offscreen session."""
    from PyQt6.QtWidgets import QApplication, QWidget
    from chimerax.core.commands import run
    from chimerax.atomic import Structure

    parsing, heatmap, commands, tool_mod = _load_bundle_modules()
    spec_t = importlib.util.spec_from_file_location("_cx_main_tests", Path(__file__).parent / "test_chimerax_esm_msr.py")
    main_tests = importlib.util.module_from_spec(spec_t)
    spec_t.loader.exec_module(main_tests)

    app = QApplication.instance() or QApplication(["cx_stress_test"])

    class _ShimMTW:
        def __init__(self, tool_instance, **kwargs):
            self.tool_instance = tool_instance
            self.ui_area = QWidget()
            self.ui_area.resize(520, 820)

        def manage(self, placement=None, **kwargs):
            self.ui_area.show()

        def cleanup(self):
            self.ui_area.close()

    orig_mtw = tool_mod.MainToolWindow
    tool_mod.MainToolWindow = _ShimMTW

    work = Path(tempfile.mkdtemp(prefix="cx_stress_offscreen_"))
    xdg = work / "xdg"
    xdg.mkdir()
    old_xdg = os.environ.get("XDG_CONFIG_HOME")
    os.environ["XDG_CONFIG_HOME"] = str(xdg)

    try:
        # 1. Verify chimerax_path normalization
        assert commands.chimerax_path(r"C:\Users\Jane Doe\esm-msr\model.pdb") == "C:/Users/Jane Doe/esm-msr/model.pdb"

        # 2. Build fixtures: primary NMR 3-model ensemble (#1.1..#1.3) + unrelated second structure (#2) + ligand-only chain W
        fx = main_tests.generate_synthetic_fixtures(work / "fx")
        base_pdb_text = fx["pdb"].read_text(encoding="utf-8")
        nmr_body = "\n".join(l for l in base_pdb_text.splitlines() if l.strip() != "END")
        nmr_with_water = (
            nmr_body + "\n"
            "HETATM  999  O   HOH W 101      25.000  25.000  25.000  1.00 20.00           O\n"
        )
        nmr_pdb = work / "nmr_ensemble.pdb"
        nmr_pdb.write_text(
            f"MODEL        1\n{nmr_with_water}\nENDMDL\n"
            f"MODEL        2\n{nmr_body}\nENDMDL\n"
            f"MODEL        3\n{nmr_body}\nENDMDL\nEND\n",
            encoding="utf-8",
        )
        other_pdb = work / "other_unrelated.pdb"
        shutil.copy(fx["pdb"], other_pdb)

        run(session, f'open "{nmr_pdb}"')
        other_m = run(session, f'open "{other_pdb}"')[0]
        assert isinstance(other_m, Structure)
        m1_1 = next(m for m in session.models.list(type=Structure) if m.id_string == "1.1")
        m1_2 = next(m for m in session.models.list(type=Structure) if m.id_string == "1.2")
        m1_3 = next(m for m in session.models.list(type=Structure) if m.id_string == "1.3")

        tool = tool_mod.ESM_MSR_Tool(session, "ESM_MSR")
        app.processEvents()
        assert tool.nearby_atom_color_edit.text().strip() == "orange"

        # 2b. First-run environment status banner + _EnvSetupDialog + live QProcess dry-run setup
        tool.python_env_edit.setText(str(work / "missing_env_dir"))
        app.processEvents()
        assert tool.env_banner_setup_btn.isVisible(), "First-run One-Click Setup button should show when env is missing"
        assert "No ESM-MSR Python environment" in tool.env_status_label.text()

        # Simulate a ready env folder on disk -> banner flips to green ready badge
        fake_ready_env = work / "ready_venv"
        (fake_ready_env / "bin").mkdir(parents=True)
        fake_py = fake_ready_env / "bin" / "python"
        fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
        for pkg_name in ("torch", "esm", "esm_msr"):
            (fake_ready_env / "lib" / "python3.11" / "site-packages" / pkg_name).mkdir(parents=True)
        tool.python_env_edit.setText(str(fake_py))
        app.processEvents()
        assert not tool.env_banner_setup_btn.isVisible()
        assert "Python env ready" in tool.env_status_label.text()

        # Inspect _EnvSetupDialog defaults (uses ChimeraX bundled Python 3.11 + auto-detected repo)
        dlg = tool_mod._EnvSetupDialog(
            base_repo_path=str(_REPO_ROOT),
            initial_env_dir=str(work / "gui_msr_venv"),
        )
        req = dlg.get_request()
        assert Path(req["repo_dir"]).resolve() == _REPO_ROOT.resolve()
        assert Path(req["env_dir"]).resolve() == (work / "gui_msr_venv").resolve()
        assert os.path.isfile(req["base_python"])
        assert dlg.install_button.isEnabled()
        dlg.skip_venv_checkbox.setChecked(True)
        assert not dlg.recreate_checkbox.isEnabled()
        dlg.skip_venv_checkbox.setChecked(False)
        dlg.close()

        # Simulate ChimeraX 1.13 (Python 3.14): _EnvSetupDialog must enable Install with Auto-download Portable Python 3.11
        # AND keep the platform-specific MB estimate identical across dropdown, intro, and green status text!
        dlg_314 = tool_mod._EnvSetupDialog(
            base_repo_path=str(_REPO_ROOT),
            initial_env_dir=str(work / "gui_msr_venv_314"),
            base_pythons=[
                {
                    "path": tool_mod.AUTO_PORTABLE_PYTHON_SENTINEL,
                    "version": (3, 11, 18),
                    "version_str": "3.11.18",
                    "source": "Portable Python 3.11 (auto-download)",
                    "is_bundled": False,
                    "is_portable": True,
                    "is_portable_auto": True,
                    "size_mb": 28.5,
                    "label": "Auto-download Portable Python 3.11.18 (Recommended — ~28 MB; ChimeraX uses Python 3.14)",
                }
            ],
        )
        assert dlg_314.install_button.isEnabled(), "Install Environment must be enabled when auto-download portable Python 3.11 is selected"
        assert "auto-download portable Python" in dlg_314.status_label.text()
        assert "~28 MB" in dlg_314.intro_label.text() and "~28 MB" in dlg_314.status_label.text()
        assert dlg_314.get_request()["base_python"] == tool_mod.AUTO_PORTABLE_PYTHON_SENTINEL
        dlg_314.close()

        # Verify inference completion immediately refreshes Tab 1's base_model_status label (e.g. after auto-downloading weights)
        from unittest.mock import patch as _mock_patch

        fake_home = work / "isolated_hf_home"
        fake_weights_dir = work / "auto_dl_weights"
        fake_home.mkdir(parents=True, exist_ok=True)
        fake_weights_dir.mkdir(parents=True, exist_ok=True)
        with _mock_patch.dict(os.environ, {"HOME": str(fake_home), "HF_HUB_CACHE": "", "HF_HOME": ""}):
            tool.base_model_loc_edit.setText(str(fake_weights_dir))
            esm3_idx = tool.backbone_combobox.findData("esm3_sm_open_v0")
            assert esm3_idx >= 0
            tool.backbone_combobox.setCurrentIndex(esm3_idx)
            tool._refresh_base_model_status()
            app.processEvents()
            assert "not cached" in tool.base_model_status_label.text().lower(), tool.base_model_status_label.text()
            # Simulate ESM3 weights being cached during a live inference run, then finish inference
            (fake_weights_dir / "data" / "weights").mkdir(parents=True, exist_ok=True)
            (fake_weights_dir / "data" / "weights" / "esm3_sm_open_v1.pth").write_bytes(b"weights")
            (fake_weights_dir / "data" / "weights" / "esm3_structure_encoder_v0.pth").write_bytes(b"vqvae")
            tool._active_task_kind = "inference"
            tool._active_run_output_csv = str(work / "pred_done.csv")
            tool._on_proc_finished(0, tool_mod._PROC_NORMAL_EXIT)
            app.processEvents()
            assert (
                "cached" in tool.base_model_status_label.text().lower()
                and "not cached" not in tool.base_model_status_label.text().lower()
            ), tool.base_model_status_label.text()
        tool.base_model_loc_edit.setText("")
        app.processEvents()

        # Live QProcess dry-run with AUTO_PORTABLE_PYTHON_SENTINEL (verifies --download_portable_python wiring end-to-end)
        portable_dry_dir = work / "portable_dry_venv"
        assert tool.start_env_setup(
            repo_dir=str(_REPO_ROOT),
            env_dir=str(portable_dry_dir),
            base_python=tool_mod.AUTO_PORTABLE_PYTHON_SENTINEL,
            backend="cpu",
            dry_run=True,
        )
        t0_p = time.monotonic()
        while tool.proc is not None and (time.monotonic() - t0_p) < 30.0:
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        assert tool.proc is None
        assert "Environment setup complete" in tool.status_label.text(), f"Portable dry-run status: {tool.status_label.text()}"

        # Live unmocked QProcess dry-run environment setup (creates a real venv using ChimeraX bundled Python 3.11!)
        dry_venv_dir = work / "live dry venv"
        assert tool.start_env_setup(
            repo_dir=str(_REPO_ROOT),
            env_dir=str(dry_venv_dir),
            base_python=req["base_python"],
            backend="cpu",
            dry_run=True,
        )
        t0 = time.monotonic()
        while tool.proc is not None and (time.monotonic() - t0) < 45.0:
            app.processEvents()
            time.sleep(0.05)
        app.processEvents()
        assert tool.proc is None
        expected_vpy = dry_venv_dir / "bin" / "python"
        assert expected_vpy.is_file(), f"Expected real venv python at {expected_vpy}"
        assert Path(tool.python_env_edit.text().strip()) == expected_vpy
        assert "Environment setup complete" in tool.status_label.text(), f"Got status: {tool.status_label.text()}"
        tool.toggle_log_button.setChecked(False)

        # 3. _update_paths_from_base_repo preserves a valid existing python_env!
        tool.python_env_edit.setText(sys.executable)
        tool._update_paths_from_base_repo(str(_REPO_ROOT), is_init=False)
        assert tool.python_env_edit.text().strip() == sys.executable

        # 4. _browse_base_repo auto-ascends from ChimeraX-ESM_MSR/ to repo root
        with patch.object(tool_mod.QFileDialog, "getExistingDirectory", return_value=str(_BUNDLE_ROOT)):
            tool._browse_base_repo()
        assert Path(tool.base_repo_path_edit.text().strip()).resolve() == _REPO_ROOT.resolve()

        # 5. Base Model auto-switches back to Auto (from checkpoint) when selecting a checkpoint of a different backbone
        tool.backbone_combobox.setCurrentIndex(tool.backbone_combobox.findData("esmc_600m"))
        fake_lora_dir = work / "fake_esm3_lora"
        fake_lora_dir.mkdir(exist_ok=True)
        (fake_lora_dir / "hparams.yaml").write_text("backbone: esm3_sm_open_v0\nlora_alpha_wt: 4\nlora_alpha_mt: 16\n", encoding="utf-8")
        esm3_ckpt = str(fake_lora_dir / "lora_seed1.safetensors")
        Path(esm3_ckpt).write_bytes(b"fake_safetensors")
        tool._sync_backbone_after_checkpoint_select(esm3_ckpt)
        assert tool.backbone_combobox.currentIndex() == 0

        # 6. Water-only chain 'W' is rejected upfront before spawning a subprocess
        idx_m1_1 = tool.pred_model_combobox.findData("1.1")
        assert idx_m1_1 >= 0
        tool.pred_model_combobox.setCurrentIndex(idx_m1_1)
        tool.pred_chain_id_combobox.setCurrentText("W")
        tool.base_repo_path_edit.setText(str(_REPO_ROOT))
        tool.python_env_edit.setText(sys.executable)
        tool.script_output_csv_path_edit.setText(str(work / "auto_created_subdir" / "out.csv"))
        tool.zero_shot_checkbox.setChecked(True)
        tool.radio_full.setChecked(True)
        with patch.object(tool_mod.QMessageBox, "critical"):
            tool._initiate_run_prediction_script()
        assert "No Protein Residues in Chain" in tool.status_label.text() or "Cα" in tool.status_label.text() or tool.proc is None

        # 7. Auto-creates missing output CSV parent directory + negative --screen_residues=-2,15A + PYTHONUTF8=1
        tool.pred_chain_id_combobox.setCurrentText("A")
        tool.selected_residues_edit.setText("-2,15A")
        captured = []

        class _CaptureProc:
            def __init__(self):
                self._state = tool_mod._PROC_NOT_RUNNING
                self._env = None
                self.readyReadStandardOutput = type("_S", (), {"connect": lambda self, fn: None})()
                self.errorOccurred = type("_S", (), {"connect": lambda self, fn: None})()
                self.finished = type("_S", (), {"connect": lambda self, fn: None})()

            def setProcessChannelMode(self, m): pass
            def setWorkingDirectory(self, wd): pass
            def setProcessEnvironment(self, env): self._env = env
            def state(self): return self._state
            def processId(self): return 0
            def kill(self): self._state = tool_mod._PROC_NOT_RUNNING
            def waitForFinished(self, _ms): return True
            def deleteLater(self): pass
            def start(self, prog, args):
                self._state = 2
                captured.append((prog, list(args), self._env.value("PYTHONUTF8", "")))

        nested_out = work / "auto_created_subdir" / "nested_out.csv"
        assert not nested_out.parent.exists()
        tool.script_output_csv_path_edit.setText(str(nested_out))
        with patch.object(tool_mod, "QProcess", _CaptureProc):
            tool._initiate_run_prediction_script()
            assert nested_out.parent.is_dir()
            assert len(captured) == 1
            assert "--screen_residues=-2,15A" in captured[0][1]
            assert captured[0][2] == "1"
            tool._stop_prediction_script(silent=True)

        # 8. Real unmocked QProcess FAILURE UX -> auto-expands log console & shows Python error in status
        real_py = shutil.which("python3") or os.path.join(sys.prefix, "bin", "python3.11")
        assert not tool.toggle_log_button.isChecked()
        tool._launch_subprocess(
            real_py,
            ["-u", "-c", "import sys; print('starting'); raise ModuleNotFoundError(\"No module named 'fake_esm'\")"],
            str(work),
            task_kind="inference",
            title_banner="Real Failure UX Probe",
            init_msg="Running...",
        )
        t0 = time.monotonic()
        while tool.proc is not None and (time.monotonic() - t0) < 15.0:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert tool.proc is None
        assert tool.toggle_log_button.isChecked(), "Log console should auto-expand on failure"
        assert "ModuleNotFoundError" in tool.status_label.text(), f"Got status: {tool.status_label.text()}"
        tool.toggle_log_button.setChecked(False)

        # 9. Real unmocked QProcess STOP cancellation -> warning status preserved (NO ProcessError.Crashed red status!)
        tool._launch_subprocess(
            real_py,
            ["-u", "-c", "import time; print('sleeping', flush=True); time.sleep(30)"],
            str(work),
            task_kind="inference",
            title_banner="Real STOP Probe",
            init_msg="Running...",
        )
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.35:
            app.processEvents()
            time.sleep(0.02)
        tool._stop_prediction_script(silent=False)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.35:
            app.processEvents()
            time.sleep(0.02)
        assert "stopped by user" in tool.status_label.text().lower(), f"Got: {tool.status_label.text()}"
        assert "Process Error" not in tool.status_label.text()

        # 10. ColorKeyModel cleanup, unrelated #2 preserved, NMR #1.2/#1.3 hidden & restored, isolate_pair_button & pair_clone_map reset
        tool.tabs.setCurrentIndex(1)
        tool.viz_model_combobox.setCurrentIndex(tool.viz_model_combobox.findData("1.1"))
        tool.viz_chain_id_combobox.setCurrentText("A")
        tool.display_mode_combo.setCurrentText("Singles")
        assert tool._load_csv_file(str(fx["full"]))
        app.processEvents()

        # Singles creates a ColorKeyModel, hides NMR siblings #1.2/#1.3, leaves unrelated #2 visible!
        assert any(type(m).__name__ == "ColorKeyModel" for m in session.models.list())
        assert other_m.display is True, "Unrelated model #2 must NOT be hidden!"
        assert m1_2.display is False and m1_3.display is False, "NMR siblings #1.2/#1.3 should hide"

        # Switch to Top-M Ranked Pairs -> ColorKeyModel must be closed!
        tool.display_mode_combo.setCurrentText("Top-M Ranked Pairs")
        assert tool._load_csv_file(str(fx["two_stage"]))
        app.processEvents()
        assert not any(type(m).__name__ == "ColorKeyModel" for m in session.models.list()), "ColorKeyModel leaked into Top-M!"
        assert other_m.display is True

        # Select pair row (enables isolate button) -> Reset clears everything & restores NMR siblings
        tool._on_results_row_clicked(0, 0)
        assert tool.isolate_pair_button.isEnabled()
        tool._reset_visualization()
        app.processEvents()
        assert not any(type(m).__name__ == "ColorKeyModel" for m in session.models.list())
        assert not tool.isolate_pair_button.isEnabled()
        assert len(commands.get_session_state(session).get("pair_clone_map") or {}) == 0
        assert other_m.display is True
        assert m1_2.display is True and m1_3.display is True, "NMR siblings should be restored on Reset"

        # 11. Unchecking Hide checkboxes restores visible transparency
        tool.wt_hide_checkbox.setChecked(True)
        assert tool.wt_stick_alpha_spinbox.value() == 100
        tool.wt_hide_checkbox.setChecked(False)
        assert tool.wt_stick_alpha_spinbox.value() == 50

        tool.mut_hide_checkbox.setChecked(True)
        tool.mut_hide_checkbox.setChecked(False)
        assert tool.mut_stick_alpha_spinbox.value() == 0

        # 12. Glycine mutant (L14G) shows visible CA sphere in Singles
        gly_csv = work / "gly_singles.csv"
        gly_csv.write_text(
            "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred\n"
            f"{fx['pdb']},edge,A,L14G,2.5,2.5,2.5,0.0\n",
            encoding="utf-8",
        )
        tool.display_mode_combo.setCurrentText("Singles")
        assert tool._load_csv_file(str(gly_csv))
        clone = next(m for m in session.models.list(type=Structure) if m.id_string == tool.mutated_model_id_strings[0])
        r14 = next(r for r in clone.residues if r.chain_id == "A" and r.number == 14)
        ca14 = next(a for a in r14.atoms if a.name == "CA")
        assert r14.name == "GLY"
        assert ca14.display is True and ca14.radius >= 0.40

        # 13. Structure-vs-CSV mismatch reports amber warning (NOT green complete)
        mismatch_csv = work / "mismatch_resnums.csv"
        mismatch_csv.write_text(
            "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,combined_pred\n"
            "other.pdb,other,A,M500V,1.5,1.5\n"
            "other.pdb,other,A,K501A,-1.0,-1.0\n",
            encoding="utf-8",
        )
        tool.display_mode_combo.setCurrentText("Singles")
        assert tool._load_csv_file(str(mismatch_csv))
        assert "Warning: 0 of 2" in tool.status_label.text(), f"Expected mismatch warning, got: {tool.status_label.text()}"

        # 14. Doubles-only CSV auto-switches to Top-M Ranked Pairs and also renders in MT epistasis
        dbl_only = work / "doubles_only.csv"
        dbl_only.write_text(
            "pdb_file,code,chain,mut_type_pdb,wt_lora_pred,mt_lora_pred,combined_pred,epi_pred,dist\n"
            f"{fx['pdb']},edge,A,A-2V:E15AK,2.0,3.0,2.5,0.5,7.5\n"
            f"{fx['pdb']},edge,A,V15I:G16A,1.5,2.5,2.0,0.5,4.2\n",
            encoding="utf-8",
        )
        tool.display_mode_combo.setCurrentText("Singles")
        assert tool._load_csv_file(str(dbl_only))
        assert tool.display_mode_combo.currentText() == "Top-M Ranked Pairs"
        assert len(tool.current_ranked_pairs) == 2
        assert tool.results_table.rowCount() == 2

        tool.display_mode_combo.setCurrentText("MT epistasis")
        assert tool._load_csv_file(str(dbl_only))
        assert "Epistasis visualization complete" in tool.status_label.text()

        # 15. Closing models in ChimeraX (`close all`) must prune mutated_model_id_strings so reused IDs aren't hidden!
        assert len(tool.mutated_model_id_strings) >= 1
        run(session, "close all")
        assert tool.mutated_model_id_strings == [], f"Stale clone IDs remained after close all: {tool.mutated_model_id_strings}"
        run(session, f"open {fx['pdb']}")  # #1
        run(session, f"open {fx['pdb']}")  # #2 (reuses former clone ID!)
        open_ids = [tool.pred_model_combobox.itemData(i) for i in range(tool.pred_model_combobox.count())]
        assert "1" in open_ids and "2" in open_ids, f"Reused model ID #2 was hidden after close all: {open_ids}"

        # 16. Load Last Output must refuse to silently overlay onto another open model when source model was closed or replaced!
        live_m2 = next(m for m in session.models.list(type=Structure) if m.id_string == "2")
        tool.predicted_output_path = str(dbl_only)
        tool._last_run_model_id = "2"
        tool._last_run_model_name = live_m2.name
        tool._last_run_model_obj = live_m2
        tool._last_run_chain = "A"
        run(session, "close #2")
        before_cnt = len(session.models.list(type=Structure))
        tool._handle_load_last_output()
        assert len(session.models.list(type=Structure)) == before_cnt, "Load Last Output overlaid deleted #2 onto #1!"
        assert "no longer open" in tool.status_label.text().lower(), f"Unexpected status: {tool.status_label.text()}"

        # Even if a NEW structure is opened and reuses #2, _last_run_model_obj identity guard must still block silent overlay!
        run(session, f"open {fx['pdb']}")  # brand new #2
        before_cnt2 = len(session.models.list(type=Structure))
        tool._handle_load_last_output()
        assert len(session.models.list(type=Structure)) == before_cnt2, "Load Last Output overlaid dead #2 onto newly opened #2!"
        assert "no longer open" in tool.status_label.text().lower()

        # 17. Grab Selection filters non-polymer HOH/ligands (PT_NONE) and accepts NMR sibling conformers (#1.2 -> #1.1)!
        nmr_solv_pdb = work / "nmr_with_water_ligand.pdb"
        nmr_solv_pdb.write_text(
            "MODEL        1\n"
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N\n"
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C\n"
            "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C\n"
            "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O\n"
            "ATOM      5  N   GLY A  10A      3.300   1.550   0.000  1.00 20.00           N\n"
            "ATOM      6  CA  GLY A  10A      4.000   2.830   0.000  1.00 20.00           C\n"
            "ATOM      7  C   GLY A  10A      5.500   2.600   0.000  1.00 20.00           C\n"
            "ATOM      8  O   GLY A  10A      6.000   1.500   0.000  1.00 20.00           O\n"
            "HETATM    9  S1  SO4 A 203       8.000   8.000   8.000  1.00 20.00           S\n"
            "HETATM   10  O   HOH A 301      10.000  10.000  10.000  1.00 20.00           O\n"
            "ENDMDL\n"
            "MODEL        2\n"
            "ATOM     11  N   ALA A   1       0.100   0.000   0.000  1.00 20.00           N\n"
            "ATOM     12  CA  ALA A   1       1.558   0.000   0.000  1.00 20.00           C\n"
            "ATOM     13  C   ALA A   1       2.109   1.420   0.000  1.00 20.00           C\n"
            "ATOM     14  O   ALA A   1       1.351   2.390   0.000  1.00 20.00           O\n"
            "ATOM     15  N   GLY A  10A      3.400   1.550   0.000  1.00 20.00           N\n"
            "ATOM     16  CA  GLY A  10A      4.100   2.830   0.000  1.00 20.00           C\n"
            "ATOM     17  C   GLY A  10A      5.600   2.600   0.000  1.00 20.00           C\n"
            "ATOM     18  O   GLY A  10A      6.100   1.500   0.000  1.00 20.00           O\n"
            "HETATM   19  S1  SO4 A 203       8.100   8.000   8.000  1.00 20.00           S\n"
            "HETATM   20  O   HOH A 301      10.100  10.000  10.000  1.00 20.00           O\n"
            "ENDMDL\n"
            "END\n",
            encoding="utf-8",
        )
        run(session, "close all")
        run(session, f"open {nmr_solv_pdb}")  # #1.1 and #1.2
        run(session, f"open {fx['pdb']}")  # #2 unrelated structure
        idx_11 = tool.pred_model_combobox.findData("1.1")
        assert idx_11 >= 0
        tool.pred_model_combobox.setCurrentIndex(idx_11)
        # Select ONLY NMR sibling #1.2 amino residues + SO4 203 + HOH 301 + unrelated #2!
        run(session, "select #1.2/A:1,10A,203,301 | #2/A")
        tool._grab_selection()
        assert tool.selected_residues_edit.text().strip() == "1,10A", (
            f"Expected '1,10A' (skipping SO4 203, HOH 301, and #2 while accepting NMR sibling #1.2), "
            f"got {tool.selected_residues_edit.text()!r} (status={tool.status_label.text()!r})"
        )
        assert "solvent/ligand" in tool.status_label.text().lower()

        # Check #18: Contaminated env triggers amber Repair banner & runtime ImportError switches green env to Repair
        tool.tabs.setCurrentIndex(0)
        contam_dir = work / "contam_conda_env"
        contam_py = contam_dir / "bin" / "python"
        contam_py.parent.mkdir(parents=True)
        contam_py.write_text("#!/bin/sh\n", encoding="utf-8")
        contam_sp = contam_dir / "lib" / "python3.11" / "site-packages"
        for p in ("torch", "esm", "esm_msr"):
            (contam_sp / p).mkdir(parents=True)
        (contam_dir / "conda-meta").mkdir(parents=True)
        (contam_dir / "conda-meta" / "scipy-1.16.0-py311.json").write_text(
            '{"name": "scipy", "version": "1.16.0"}', encoding="utf-8"
        )
        sc_di = contam_sp / "scipy-1.14.1.dist-info"
        sc_di.mkdir(parents=True)
        (sc_di / "METADATA").write_text("Name: scipy\nVersion: 1.14.1\n", encoding="utf-8")
        tool.python_env_edit.setText(str(contam_py))
        app.processEvents()
        assert "contaminated" in tool.env_status_label.text().lower()
        assert tool.env_banner_setup_btn.isVisible()
        assert "Repair" in tool.env_banner_setup_btn.text()

        # Switching to clean ready env restores green Ready badge
        tool.python_env_edit.setText(str(fake_py))
        app.processEvents()
        assert "ready" in tool.env_status_label.text().lower()
        assert not tool.env_banner_setup_btn.isVisible()

        # Runtime SciPy ImportError crash triggers Repair / Clean Setup... banner even on previously-green env
        tool._active_task_kind = "inference"
        tool._active_run_python = os.path.normpath(os.path.abspath(str(fake_py)))
        tool._last_error_lines = [
            "ImportError: cannot import name '_promote' from 'scipy.spatial.transform._rotation'"
        ]
        tool._last_error_summary = tool._last_error_lines[0]
        tool._on_proc_finished(1, tool_mod._PROC_NORMAL_EXIT)
        app.processEvents()
        assert tool.env_banner_setup_btn.isVisible()
        assert "Repair" in tool.env_banner_setup_btn.text()

        # Check #19: Bulk apply_swapaa must NEVER trigger ChimeraX's interactive "Really swap side chains?" popup
        import chimerax.ui.ask as _cx_ask
        from chimerax.swap_res import cmd as _sr_cmd
        orig_ask = _cx_ask.ask
        orig_check_num = _sr_cmd._check_num_residues
        try:
            def _forbid_ask(*_a, **_kw):
                raise AssertionError(f"Unexpected interactive confirm dialog during apply_swapaa: {_a} {_kw}")
            _cx_ask.ask = _forbid_ask
            _sr_cmd._check_num_residues = _forbid_ask
            live_m2 = next(m for m in session.models.list(type=Structure) if m.id_string == "2")
            clone_chk19 = commands.create_mutated_clone(session, live_m2, suffix="chk19_bulk_swap")
            bulk_plan = {
                ("A", (r.number, (r.insertion_code or "").strip())): "W"
                for r in list(clone_chk19.residues)[:6]
                if r.chain_id == "A" and r.name != "TRP"
            }
            assert len(bulk_plan) >= 4
            swapped = commands.apply_swapaa(session, clone_chk19.id_string, clone_chk19, bulk_plan, fast_threshold=2)
            assert swapped == len(bulk_plan)
            # Confirm side chains were actually mutated to TRP
            mutated_lookup = commands.build_residue_lookup(clone_chk19)
            for key in bulk_plan:
                assert mutated_lookup[key].name == "TRP"
            session.models.close([clone_chk19])
        finally:
            _cx_ask.ask = orig_ask
            _sr_cmd._check_num_residues = orig_check_num

        tool.delete()
        print("CHIMERAX_STRESS_SUITE_OK")
    finally:
        tool_mod.MainToolWindow = orig_mtw
        if old_xdg is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = old_xdg
        shutil.rmtree(work, ignore_errors=True)


def test_chimerax_stress_hardening_offscreen():
    """Run all ChimeraX --offscreen stress-hardening assertions."""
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
    assert "CHIMERAX_STRESS_SUITE_OK" in proc.stdout


def test_spaced_path_wheel_build_and_install(tmp_path):
    """Verify devel build + toolshed install succeeds when bundle path contains spaces & parentheses."""
    chimerax_bin = shutil.which("chimerax")
    assert chimerax_bin is not None, "chimerax executable not found on PATH"

    spaced_bundle = tmp_path / "My Protein Project (v1)" / "ChimeraX-ESM_MSR"
    spaced_bundle.parent.mkdir(parents=True)
    shutil.copytree(
        _BUNDLE_ROOT,
        spaced_bundle,
        ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__", ".pytest_cache"),
    )

    iso_home = tmp_path / "iso home"
    iso_home.mkdir()
    env = os.environ.copy()
    env["HOME"] = str(iso_home)
    env["XDG_CONFIG_HOME"] = str(iso_home / ".config")
    env["XDG_DATA_HOME"] = str(iso_home / ".local" / "share")
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["QT_QPA_PLATFORM"] = "offscreen"

    p_build = subprocess.run(
        [chimerax_bin, "--nogui", "--exit", "--cmd", f'devel build "{spaced_bundle}"'],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p_build.returncode == 0, p_build.stderr + "\n" + p_build.stdout
    wheels = list((spaced_bundle / "dist").glob("chimerax_esm_msr-*.whl"))
    assert len(wheels) == 1

    p_inst = subprocess.run(
        [chimerax_bin, "--nogui", "--exit", "--cmd", f'toolshed install "{wheels[0]}" user true noDeps true'],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p_inst.returncode == 0, p_inst.stderr + "\n" + p_inst.stdout

    # Verify real ChimeraX direct_url.json scraping finds the spaced-path repo root!
    (spaced_bundle.parent / "src" / "esm_msr").mkdir(parents=True)
    (spaced_bundle.parent / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")
    probe_script = tmp_path / "probe_repo_scrape.py"
    probe_script.write_text(
        "from chimerax.ESM_MSR.parsing import detect_installed_base_repo\n"
        "repo, src = detect_installed_base_repo(module_file=None)\n"
        "print('SCRAPED_REPO:', repo, '|', src)\n",
        encoding="utf-8",
    )
    p_scrape = subprocess.run(
        [chimerax_bin, "--nogui", "--exit", "--script", str(probe_script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_scrape.returncode == 0, p_scrape.stderr + "\n" + p_scrape.stdout
    assert str(spaced_bundle.parent) in p_scrape.stdout
    assert "direct_url.json" in p_scrape.stdout


def test_direct_url_repo_scraping_backend_detection_and_setup_script(tmp_path):
    """Verify cross-platform direct_url.json scraping, ChimeraX Python detection, backend recommendation, and setup_env.py."""
    parsing, _, _ = _load_pure_modules()
    # 1. Windows & POSIX direct_url.json parsing (with spaces)
    win_json = json.dumps(
        {
            "url": "file:///C:/Users/Jane%20Doe/Downloads/esm-msr-main/ChimeraX-ESM_MSR/dist/ChimeraX_ESM_MSR-0.6.0-py3-none-any.whl"
        }
    )
    win_path = parsing.parse_direct_url_to_path(win_json)
    assert win_path is not None and "Jane Doe" in win_path and win_path.startswith("C:")

    fake_repo = tmp_path / "esm-msr (user copy)"
    (fake_repo / "src" / "esm_msr").mkdir(parents=True)
    (fake_repo / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")
    (fake_repo / "pyproject.toml").write_text("[project]\nname='esm-msr'\n", encoding="utf-8")
    wheel_path = fake_repo / "ChimeraX-ESM_MSR" / "dist" / "chimerax_esm_msr-0.6.0-py3-none-any.whl"
    wheel_path.parent.mkdir(parents=True)
    wheel_path.write_bytes(b"")

    posix_json = json.dumps({"url": wheel_path.as_uri()})
    repo_found, src_lbl = parsing.detect_installed_base_repo(
        module_file=None,
        dist_direct_url_text=posix_json,
    )
    assert Path(repo_found).resolve() == fake_repo.resolve()
    assert "direct_url.json" in src_lbl

    # Fallback local folder scan
    repo_scan, scan_lbl = parsing.detect_installed_base_repo(
        module_file=None,
        extra_search_roots=[str(fake_repo)],
        dist_direct_url_text="",
    )
    assert Path(repo_scan).resolve() == fake_repo.resolve()
    assert "directory scan" in scan_lbl

    # 2. ChimeraX bundled Python detection (compatible 3.11 vs incompatible 3.13)
    cx_py = parsing.detect_chimerax_python()
    assert cx_py is not None
    assert os.path.isfile(cx_py[0])
    assert cx_py[1][0] == 3 and 11 <= cx_py[1][1] < 13
    assert parsing.detect_chimerax_python(version_info=(3, 13, 0)) is None

    # 2b. macOS ChimeraX.app bundle layout detection (Contents/MacOS/ChimeraX -> Contents/bin/python3.11)
    mac_app = tmp_path / "ChimeraX-1.11.1.app" / "Contents"
    (mac_app / "MacOS").mkdir(parents=True)
    (mac_app / "bin").mkdir(parents=True)
    mac_cx_exe = mac_app / "MacOS" / "ChimeraX"
    mac_cx_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    mac_cx_py = mac_app / "bin" / "python3.11"
    mac_cx_py.write_text("#!/bin/sh\n", encoding="utf-8")
    mac_det = parsing.detect_chimerax_python(
        prefix=str(tmp_path / "nonexistent_prefix"),
        base_prefix=str(tmp_path / "nonexistent_base"),
        executable=str(mac_cx_exe),
        version_info=(3, 11, 9),
        system_name="Darwin",
    )
    assert mac_det is not None
    assert Path(mac_det[0]).resolve() == mac_cx_py.resolve()
    assert mac_det[1] == (3, 11, 9)

    # 2c. OS stub guards: macOS /usr/bin/python* (Apple CLT popup) & Windows Store WindowsApps aliases
    assert parsing.is_os_stub_python("/usr/bin/python3", system_name="Darwin") is True
    assert parsing.is_os_stub_python("/usr/bin/python", system_name="Darwin") is True
    assert parsing.is_os_stub_python("/usr/bin/python3.9", system_name="Darwin") is True
    assert parsing.is_os_stub_python("/opt/homebrew/bin/python3.11", system_name="Darwin") is False
    assert parsing.is_os_stub_python(str(mac_cx_py), system_name="Darwin") is False
    assert parsing.is_os_stub_python("/usr/bin/python3", system_name="Linux") is False
    assert (
        parsing.is_os_stub_python(
            r"C:\Users\Jane\AppData\Local\Microsoft\WindowsApps\python3.exe", system_name="Windows"
        )
        is True
    )
    assert (
        parsing.is_os_stub_python(r"C:\Program Files\ChimeraX 1.11.1\bin\python.exe", system_name="Windows")
        is False
    )

    # Critical macOS regression check: discover_base_pythons & resolve_python_command("") must NEVER invoke /usr/bin/python3!
    from unittest.mock import patch

    probed_cmds = []

    def _spy_run(cmd, *a, **kw):
        probed_cmds.append(list(cmd))
        raise AssertionError(f"Should never execute macOS stub python: {cmd}")

    with patch.object(parsing.shutil, "which", side_effect=lambda name: "/usr/bin/python3" if name == "python3" else None):
        with patch.object(parsing.subprocess, "run", side_effect=_spy_run):
            assert parsing._probe_python_version("/usr/bin/python3", system_name="Darwin") is None
            prog_mac, _args_mac, err_mac = parsing.resolve_python_command("", system_name="Darwin")
            assert prog_mac is None and err_mac is not None
            with patch.object(parsing, "detect_chimerax_python", return_value=(str(mac_cx_py), (3, 11, 9))):
                with patch.object(parsing.os.path, "isfile", side_effect=lambda p: p in ("/usr/bin/python3", str(mac_cx_py))):
                    found_mac = parsing.discover_base_pythons(system_name="Darwin")
            assert found_mac and found_mac[0]["is_bundled"] is True
            assert Path(found_mac[0]["path"]).resolve() == mac_cx_py.resolve()
            assert not probed_cmds, f"Unexpectedly executed stub python(s): {probed_cmds}"

    # 2d. ChimeraX 1.13+ (Python 3.14): detect_chimerax_python(allow_any_version=True) + auto-portable Python 3.11 #1!
    mac_314_app = tmp_path / "ChimeraX-1.13.app" / "Contents"
    (mac_314_app / "MacOS").mkdir(parents=True)
    (mac_314_app / "bin").mkdir(parents=True)
    mac_314_exe = mac_314_app / "MacOS" / "ChimeraX"
    mac_314_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    mac_314_py = mac_314_app / "bin" / "python3.14"
    mac_314_py.write_text("#!/bin/sh\n", encoding="utf-8")
    assert (
        parsing.detect_chimerax_python(
            prefix=str(tmp_path / "no_pref"),
            base_prefix=str(tmp_path / "no_base"),
            executable=str(mac_314_exe),
            version_info=(3, 14, 0),
            system_name="Darwin",
        )
        is None
    )
    det_314_any = parsing.detect_chimerax_python(
        prefix=str(tmp_path / "no_pref"),
        base_prefix=str(tmp_path / "no_base"),
        executable=str(mac_314_exe),
        version_info=(3, 14, 0),
        system_name="Darwin",
        allow_any_version=True,
    )
    assert det_314_any is not None and Path(det_314_any[0]).resolve() == mac_314_py.resolve()
    assert det_314_any[1] == (3, 14, 0)

    # All 6 OS/CPU targets have pinned SHA-256 portable CPython 3.11 assets
    for os_name, arch in (
        ("Darwin", "arm64"),
        ("Darwin", "x86_64"),
        ("Windows", "AMD64"),
        ("Windows", "ARM64"),
        ("Linux", "x86_64"),
        ("Linux", "aarch64"),
    ):
        asset = parsing.get_portable_python_asset(system_name=os_name, machine_name=arch)
        assert asset is not None and asset["sha256"] and asset["url"].startswith("https://")

    # When ChimeraX is Python 3.14 (and no system Python 3.11/3.12 exists), discover_base_pythons ranks Auto-download #1!
    def _fake_detect_cx(system_name=None, allow_any_version=False, **_kw):
        return (str(mac_314_py), (3, 14, 0)) if allow_any_version else None

    with patch.object(parsing, "detect_chimerax_python", side_effect=_fake_detect_cx):
        with patch.object(parsing.shutil, "which", return_value="/usr/bin/python3"):
            with patch.object(parsing.os.path, "isfile", return_value=False):
                found_314 = parsing.discover_base_pythons(
                    system_name="Darwin",
                    machine_name="arm64",
                    portable_cache_dir=str(tmp_path / "empty_portable_cache"),
                )
    assert found_314, "Expected Auto-download Portable Python 3.11 fallback when ChimeraX uses Python 3.14"
    assert found_314[0]["path"] == parsing.AUTO_PORTABLE_PYTHON_SENTINEL
    assert found_314[0]["is_portable_auto"] is True
    assert "3.14" in found_314[0]["label"] and "Recommended" in found_314[0]["label"]

    # 3. Hardware / PyTorch backend recommendations
    r_5090 = parsing.detect_pytorch_backend_recommendation(
        system_name="Windows", machine_name="AMD64", nvidia_smi_output="NVIDIA GeForce RTX 5090, 621.47"
    )
    assert r_5090["backend"] == "cu128" and r_5090["recommended_device"] == "cuda"

    r_3090_old = parsing.detect_pytorch_backend_recommendation(
        system_name="Linux", machine_name="x86_64", nvidia_smi_output="NVIDIA GeForce RTX 3090, 535.104.05"
    )
    assert r_3090_old["backend"] == "cu126"

    r_legacy = parsing.detect_pytorch_backend_recommendation(
        system_name="Linux", machine_name="x86_64", nvidia_smi_output="Tesla V100, 515.65"
    )
    assert r_legacy["backend"] == "cu124"

    r_cpu = parsing.detect_pytorch_backend_recommendation(
        system_name="Windows", machine_name="AMD64", nvidia_smi_output=""
    )
    assert r_cpu["backend"] == "cpu" and r_cpu["recommended_device"] == "cpu"

    r_mac = parsing.detect_pytorch_backend_recommendation(system_name="Darwin", machine_name="arm64")
    assert r_mac["backend"] == "pypi" and r_mac["recommended_device"] == "cpu"

    # 4. Structured progress & completion line parsers
    assert parsing.parse_setup_progress_line("[ESM_MSR_SETUP_PROGRESS] 45 Installing PyTorch...") == (45, "Installing PyTorch...")
    done = parsing.parse_setup_done_line('[ESM_MSR_SETUP_DONE] {"ok": true, "python_path": "/tmp/v/bin/python"}')
    assert done == {"ok": True, "python_path": "/tmp/v/bin/python"}

    # 5. Real setup_env.py --dry_run via ChimeraX bundled Python (verifies symlink preservation + working pip!)
    setup_script = _BUNDLE_ROOT / "src" / "setup_env.py"
    env_dir = tmp_path / "spaced msr_venv"
    res = subprocess.run(
        [cx_py[0], "-u", str(setup_script), "--repo_dir", str(fake_repo), "--env_dir", str(env_dir), "--backend", "cpu", "--dry_run"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "--prefer-binary" in res.stdout
    done_lines = [parsing.parse_setup_done_line(ln) for ln in res.stdout.splitlines()]
    done_payload = next((d for d in done_lines if d is not None), None)
    assert done_payload is not None and done_payload["ok"] is True
    vpy = Path(done_payload["python_path"])
    assert vpy.is_file()
    # Critical: returned path must point INSIDE env_dir (preserving POSIX symlink, not resolving to base Python!)
    assert str(env_dir.resolve()) in str(vpy)
    pip_ver = subprocess.run([str(vpy), "-m", "pip", "--version"], capture_output=True, text=True, timeout=20)
    assert pip_ver.returncode == 0 and str(env_dir.resolve()) in pip_ver.stdout

    # 6. setup_env.py --download_portable_python --dry_run (verifies planned URL/SHA + clean JSON payload)
    port_res = subprocess.run(
        [
            cx_py[0],
            "-u",
            str(setup_script),
            "--repo_dir",
            str(fake_repo),
            "--env_dir",
            str(tmp_path / "portable_dry_env"),
            "--backend",
            "pypi",
            "--download_portable_python",
            "--portable_python_dir",
            str(tmp_path / "fresh_portable_cache"),
            "--dry_run",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert port_res.returncode == 0, port_res.stdout + "\n" + port_res.stderr
    assert "python-build-standalone" in port_res.stdout and "--prefer-binary" in port_res.stdout
    port_done = next((parsing.parse_setup_done_line(ln) for ln in port_res.stdout.splitlines() if parsing.parse_setup_done_line(ln)), None)
    assert port_done is not None and port_done["ok"] is True and port_done.get("portable_python") is True


def test_apply_swapaa_fast_bulk_criteria_and_default_thresholds(monkeypatch):
    """Regression test for Bug #1: bulk swapaa uses criteria p + ignoreOtherModels true, and default thresholds avoid 100% swaps."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    src_dir = Path(__file__).resolve().parents[1] / "src"
    pkg_name = "_test_esm_msr_cmd_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(src_dir)]
    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    spec = importlib.util.spec_from_file_location(f"{pkg_name}.commands", src_dir / "commands.py")
    cmd_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.commands", cmd_mod)
    spec.loader.exec_module(cmd_mod)

    recorded_cmds = []
    monkeypatch.setattr(cmd_mod, "run", lambda _sess, cmd: recorded_cmds.append(cmd))

    class _FakeRes:
        def __init__(self, chain_id, number, insertion_code, name):
            self.chain_id = chain_id
            self.number = number
            self.insertion_code = insertion_code
            self.name = name

    class _FakeModel:
        def __init__(self, n):
            self.residues = [_FakeRes("A", i + 1, "", "ALA") for i in range(n)]

    # Small plan (<= 25 swaps): ignoreOtherModels true, no forced `criteria p`
    small_plan = {("A", (i + 1, "")): "G" for i in range(5)}
    matched_small = cmd_mod.apply_swapaa(None, "2", _FakeModel(10), small_plan)
    assert matched_small == 5
    assert len(recorded_cmds) == 5
    assert all("ignoreOtherModels true" in c and "criteria p" not in c for c in recorded_cmds)

    # Large plan (> 25 swaps): batches by (chain, target AA) with `criteria p ignoreOtherModels true`
    # and uses `seq:<AAA...>` when >2 residues share a target AA so ChimeraX never pops up "Confirm Swap"
    recorded_cmds.clear()
    large_plan = {("A", (i + 1, "")): ("G" if i < 15 else "V") for i in range(30)}
    matched_large = cmd_mod.apply_swapaa(None, "2", _FakeModel(40), large_plan)
    assert matched_large == 30
    assert len(recorded_cmds) == 2
    assert all("criteria p ignoreOtherModels true" in c for c in recorded_cmds)
    assert any("seq:" + "G" * 15 in c for c in recorded_cmds)
    assert any("seq:" + "V" * 15 in c for c in recorded_cmds)

    # Headless default singles thresholds are no longer 0.0/0.0
    assert cmd_mod.DEFAULT_SINGLES_POS_THRESHOLD == 0.5
    assert cmd_mod.DEFAULT_SINGLES_NEG_THRESHOLD == -10.0


def test_mmcif_export_for_multichar_chains_and_fast_doubles_chain_restore(tmp_path, monkeypatch):
    """Regression test for Bug #6: multi-char mmCIF chain IDs (e.g. 'AA') export as mmCIF and preserve 'AA' in CSVs."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    src_dir = Path(__file__).resolve().parents[1] / "src"
    pkg_name = "_test_esm_msr_cmd_cif_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(src_dir)]
    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    spec = importlib.util.spec_from_file_location(f"{pkg_name}.commands", src_dir / "commands.py")
    cmd_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.commands", cmd_mod)
    spec.loader.exec_module(cmd_mod)

    class _Chain:
        def __init__(self, cid):
            self.chain_id = cid

    class _Model:
        def __init__(self, id_string, name, chain_ids, n_atoms=100):
            self.id_string = id_string
            self.name = name
            self.chains = [_Chain(c) for c in chain_ids]
            self.atoms = [None] * n_atoms

    m_std = _Model("1", "1ufm", ["A", "B"], n_atoms=500)
    m_aa = _Model("2", "big_cif", ["A", "AA"], n_atoms=500)
    m_huge = _Model("3", "ribosome", ["A"], n_atoms=100001)

    assert cmd_mod.model_needs_mmcif_export(m_std, target_chain="A") is False
    assert cmd_mod.model_needs_mmcif_export(m_std, target_chain="AA") is True
    assert cmd_mod.model_needs_mmcif_export(m_aa, target_chain="A") is True
    assert cmd_mod.model_needs_mmcif_export(m_huge, target_chain="A") is True

    # create_mutated_clone must choose format mmcif for chain AA and format pdb for normal 1-char models
    recorded = []

    class _FakeSess:
        class _Models:
            def list(self, type=None):
                return []

        models = _Models()

    def _fake_run(_sess, cmd):
        recorded.append(cmd)
        return None

    monkeypatch.setattr(cmd_mod, "run", _fake_run)
    cmd_mod.create_mutated_clone(_FakeSess(), m_std)
    assert any("format pdb" in c for c in recorded)
    assert not any("format mmcif" in c for c in recorded)

    recorded.clear()
    cmd_mod.create_mutated_clone(_FakeSess(), m_aa)
    assert any("format mmcif" in c and ".cif" in c for c in recorded)
    assert not any("format pdb" in c for c in recorded)

    # fast_doubles.main with mmCIF + 2-char chain AA converts once via convert_mmcif_to_pdb,
    # passes 1-char chain 'A' to Stage 1 / distance calc / Stage 2, and restores chain 'AA' in output CSV.
    _, fast_doubles, _ = _load_pure_modules()
    cif_file = tmp_path / "two_char_chain.cif"
    cif_file.write_text("data_stub\n", encoding="utf-8")
    out_csv = tmp_path / "fd_aa_out.csv"

    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "esm_msr").mkdir(parents=True)
    (fake_repo / "src" / "esm_msr" / "__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "src" / "esm_msr" / "inference.py").write_text("# stub\n", encoding="utf-8")
    (fake_repo / "src" / "esm_msr" / "preprocess.py").write_text(
        "def convert_mmcif_to_pdb(cif_file, output_pdb, target_chain=None):\n"
        "    with open(output_pdb, 'w', encoding='utf-8') as fh:\n"
        "        fh.write(\n"
        "            'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\\n'\n"
        "            'ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 20.00           C\\n'\n"
        "            'END\\n'\n"
        "        )\n"
        "    return output_pdb, 'A'\n",
        encoding="utf-8",
    )

    stage_cmds = []

    def _fake_fd_run(cmd, cwd, env, stage_label):
        stage_cmds.append((stage_label, list(cmd)))
        out_p = Path(cmd[cmd.index("--output_csv") + 1])
        if "Stage 1" in stage_label:
            pdb_arg = cmd[cmd.index("--pdb_file") + 1]
            ch_arg = cmd[cmd.index("--chain") + 1]
            assert ch_arg == "A"
            pd.DataFrame(
                {
                    "pdb_file": [pdb_arg, pdb_arg],
                    "code": ["two", "two"],
                    "chain": [ch_arg, ch_arg],
                    "mut_type_pdb": ["A1V", "G2A"],
                    "mut_type_renumbered": ["A1V", "G2A"],
                    "wt_lora_pred": [1.5, 1.2],
                }
            ).to_csv(out_p, index=False)
        else:
            s2_in = pd.read_csv(cmd[cmd.index("--input_csv") + 1], dtype={"chain": str})
            assert s2_in["chain"].tolist() == ["A"]
            pd.DataFrame(
                {
                    "pdb_file": [s2_in["pdb_file"].iloc[0]],
                    "code": ["two"],
                    "chain": ["A"],
                    "mut_type_pdb": ["A1V:G2A"],
                    "mut_type_renumbered": ["A1V:G2A"],
                    "wt_lora_pred": [2.7],
                    "mt_lora_pred": [2.9],
                    "combined_pred": [2.8],
                    "epi_pred": [0.1],
                    "dist": [3.8],
                }
            ).to_csv(out_p, index=False)

    # Ensure isolated fake esm_msr module import does not reuse a cached real module
    for k in list(sys.modules):
        if k == "esm_msr" or k.startswith("esm_msr."):
            monkeypatch.delitem(sys.modules, k, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))

    with patch.object(fast_doubles, "_run_inference_stage", side_effect=_fake_fd_run):
        rc = fast_doubles.main(
            [
                "--repo_dir", str(fake_repo),
                "--pdb_file", str(cif_file),
                "--code", "two",
                "--chain", "AA",
                "--output_csv", str(out_csv),
                "--top_n", "5",
                "--distance_threshold", "8.0",
                "--zero_shot",
                "--device", "cpu",
                "--model_dtype", "float32",
            ]
        )
    assert rc == 0
    df_out = pd.read_csv(out_csv, dtype={"chain": str})
    assert set(df_out["chain"].tolist()) == {"AA"}
    assert set(df_out["pdb_file"].tolist()) == {str(cif_file.resolve())}
    assert "A1V:G2A" in set(df_out["mut_type_pdb"].tolist())

    # Bug #8: non-ASCII Unicode paths (e.g. C:\Users\Müller\ or Test (α β)) must not crash under Windows cp1252 stdout
    uni_dir = tmp_path / "Test (\u03b1 \u03b2)"
    uni_dir.mkdir(parents=True, exist_ok=True)
    uni_csv = uni_dir / "out_\u03b1.csv"
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    p_uni = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.reconfigure(encoding='cp1252', errors='strict'); "
            f"import importlib.util; spec = importlib.util.spec_from_file_location('fd', r'{_SRC_DIR / 'fast_doubles.py'}'); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            f"m._safe_print(r'[Done] Wrote unified CSV to {uni_csv} (\u0394\u0394G, \u00c5)');",
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_uni.returncode == 0, f"cp1252 Unicode path print failed:\n{p_uni.stderr}\n{p_uni.stdout}"
    assert "Wrote unified CSV" in p_uni.stdout


def test_env_contamination_detection_and_clean_recreate_guards(tmp_path, monkeypatch):
    """Detect mixed conda/pip contamination, pin violations, broken macOS x86_64 OpenMM wheels, and runtime crashes."""
    import json as _json
    import struct as _struct

    parsing, _, _ = _load_pure_modules()

    def _make_macho_thin(path: Path, cputype: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # 64-bit little-endian Mach-O header (0xfeedfacf, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, res)
        path.write_bytes(_struct.pack("<IIIIIIII", 0xFEEDFACF, cputype, 3, 2, 0, 0, 0, 0))

    def _make_env(name: str, *, py_minor: str = "3.11", is_conda: bool = False, pkgs: dict = None) -> tuple[Path, Path, Path]:
        env_dir = tmp_path / name
        py_exe = env_dir / "bin" / "python"
        py_exe.parent.mkdir(parents=True, exist_ok=True)
        py_exe.write_text("#!/bin/sh\n", encoding="utf-8")
        py_exe.chmod(0o755)
        sp = env_dir / "lib" / f"python{py_minor}" / "site-packages"
        for core in ("torch", "esm", "esm_msr"):
            (sp / core).mkdir(parents=True, exist_ok=True)
        if is_conda:
            (env_dir / "conda-meta").mkdir(parents=True, exist_ok=True)
        else:
            (env_dir / "pyvenv.cfg").write_text(f"version = {py_minor}.11\n", encoding="utf-8")
        for pkg, ver in (pkgs or {}).items():
            di = sp / f"{pkg}-{ver}.dist-info"
            di.mkdir(parents=True, exist_ok=True)
            (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {pkg}\nVersion: {ver}\n", encoding="utf-8")
        return env_dir, py_exe, sp

    # 1. Clean Python 3.11 venv with valid pins -> healthy
    _, clean_py, _ = _make_env(
        "clean_venv",
        pkgs={"scipy": "1.14.1", "pandas": "2.2.3", "peft": "0.14.0", "numpy": "1.26.4", "torch": "2.2.2"},
    )
    h_clean = parsing.inspect_python_env_health(str(clean_py))
    assert h_clean["healthy"] is True, h_clean
    assert h_clean["issues"] == []
    assert h_clean["is_venv"] is True and h_clean["is_conda"] is False

    # 2. Exact supervisor crash #2: mixed conda scipy 1.16.0 + pip scipy 1.14.1 + leftover _rigid_transform.py
    mixed_dir, mixed_py, mixed_sp = _make_env("mixed_conda_scipy", is_conda=True, pkgs={"scipy": "1.14.1"})
    (mixed_dir / "conda-meta" / "scipy-1.16.0-py311.json").write_text(
        _json.dumps({"name": "scipy", "version": "1.16.0"}), encoding="utf-8"
    )
    rigid_py = mixed_sp / "scipy" / "spatial" / "transform" / "_rigid_transform.py"
    rigid_py.parent.mkdir(parents=True, exist_ok=True)
    rigid_py.write_text("from scipy.spatial.transform._rotation import _promote\n", encoding="utf-8")
    h_mixed = parsing.inspect_python_env_health(str(mixed_py))
    assert h_mixed["healthy"] is False
    assert h_mixed["is_conda"] is True
    assert any("_rigid_transform.py" in i for i in h_mixed["issues"])
    assert any("Mixed conda" in i and "scipy" in i for i in h_mixed["issues"])

    # 3. Duplicate dist-info + pin violations (scipy 1.16, pandas 3.0, peft 1.0, numpy 2 + torch 2.2.2, Python 3.13)
    _, bad_pins_py, bad_sp = _make_env(
        "bad_pins",
        py_minor="3.13",
        pkgs={"scipy": "1.16.0", "pandas": "3.0.1", "peft": "1.0.0", "numpy": "2.1.0", "torch": "2.2.2"},
    )
    dup_di = bad_sp / "scipy-1.14.1.dist-info"
    dup_di.mkdir(parents=True, exist_ok=True)
    (dup_di / "METADATA").write_text("Name: scipy\nVersion: 1.14.1\n", encoding="utf-8")
    h_pins = parsing.inspect_python_env_health(str(bad_pins_py))
    assert h_pins["healthy"] is False
    joined_pins = " | ".join(h_pins["issues"])
    assert "Python 3.13" in joined_pins
    assert "Duplicate 'scipy'" in joined_pins
    assert "Incompatible scipy" in joined_pins
    assert "Incompatible pandas" in joined_pins
    assert "Incompatible peft" in joined_pins
    assert "Incompatible numpy" in joined_pins

    # 4. Exact supervisor crash #1: broken PyPI openmm 8.6.1 universal2 wheel (thin arm64 libOpenMM.dylib under x86_64 Python)
    _, x86_py, x86_sp = _make_env("x86_openmm", is_conda=True, pkgs={"scipy": "1.14.1"})
    _make_macho_thin(x86_py, 0x01000007)  # x86_64
    (x86_sp / "openmm").mkdir(parents=True, exist_ok=True)
    (x86_sp / "openmm" / "_openmm.cpython-311-darwin.so").write_bytes(b"\x00" * 16)
    _make_macho_thin(x86_sp / "OpenMM.libs" / "lib" / "libOpenMM.dylib", 0x0100000C)  # thin arm64!
    h_x86_omm = parsing.inspect_python_env_health(str(x86_py), system_name="Darwin", machine_name="x86_64")
    assert h_x86_omm["healthy"] is False
    assert any("OpenMM" in i and "x86_64" in i for i in h_x86_omm["issues"])

    # Native arm64 Python with thin arm64 libOpenMM.dylib is completely healthy
    _, arm_py, arm_sp = _make_env("arm_openmm", pkgs={"scipy": "1.14.1"})
    _make_macho_thin(arm_py, 0x0100000C)  # arm64
    (arm_sp / "openmm").mkdir(parents=True, exist_ok=True)
    (arm_sp / "openmm" / "_openmm.cpython-311-darwin.so").write_bytes(b"\x00" * 16)
    _make_macho_thin(arm_sp / "OpenMM.libs" / "lib" / "libOpenMM.dylib", 0x0100000C)  # arm64
    h_arm_omm = parsing.inspect_python_env_health(str(arm_py), system_name="Darwin", machine_name="arm64")
    assert h_arm_omm["healthy"] is True, h_arm_omm

    # 5. discover_python_environments ranks healthy ready venv above contaminated conda env and tags [needs repair]
    fake_home = tmp_path / "fake_home"
    (fake_home / ".conda").mkdir(parents=True, exist_ok=True)
    (fake_home / ".conda" / "environments.txt").write_text(
        f"{mixed_dir}\n{clean_py.parent.parent}\n", encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    found = parsing.discover_python_environments(base_repo_path=None)
    found_by_dir = {Path(e.env_dir).resolve(): e for e in found}
    assert mixed_dir.resolve() in found_by_dir
    assert clean_py.parent.parent.resolve() in found_by_dir
    assert found_by_dir[mixed_dir.resolve()].healthy is False
    assert "needs repair" in found_by_dir[mixed_dir.resolve()].label
    assert found_by_dir[clean_py.parent.parent.resolve()].healthy is True
    # Clean env must appear strictly before the contaminated conda env
    idx_clean = next(i for i, e in enumerate(found) if Path(e.env_dir).resolve() == clean_py.parent.parent.resolve())
    idx_mixed = next(i for i, e in enumerate(found) if Path(e.env_dir).resolve() == mixed_dir.resolve())
    assert idx_clean < idx_mixed

    # 6. classify_env_import_error catches both real macOS crash tracebacks & ignores normal errors
    assert parsing.classify_env_import_error(
        "ImportError: dlopen(/opt/anaconda3/envs/msr_venv/lib/python3.11/site-packages/openmm/_openmm.cpython-311-darwin.so, 0x0002): "
        "symbol not found in flat namespace '__ZN6OpenMM10Integrator11setStepSizeEd'"
    ) is not None
    assert parsing.classify_env_import_error(
        "ImportError: cannot import name '_promote' from 'scipy.spatial.transform._rotation'"
    ) is not None
    assert parsing.classify_env_import_error("ValueError: numpy.dtype size changed, may indicate binary incompatibility") is not None
    assert parsing.classify_env_import_error("FileNotFoundError: No such file or directory: 'foo.pdb'") is None
    assert parsing.classify_env_import_error("torch.cuda.OutOfMemoryError: CUDA out of memory.") is None

    # 7. setup_env.py --recreate refuses to delete a Conda environment (protects conda-meta/)
    setup_script = _BUNDLE_ROOT / "src" / "setup_env.py"
    p_refuse = subprocess.run(
        [
            sys.executable,
            str(setup_script),
            "--repo_dir", str(_REPO_ROOT),
            "--env_dir", str(mixed_dir),
            "--backend", "cpu",
            "--recreate",
            "--dry_run",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_refuse.returncode == 2
    assert "Refusing to delete Conda environment" in (p_refuse.stdout + p_refuse.stderr)
    assert mixed_dir.is_dir() and (mixed_dir / "conda-meta").is_dir()

    # 8. Offscreen PyQt6 GUI checks: _EnvSetupDialog Conda & contaminated isolated-venv safeguards
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" or not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from Qt.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])
    _, _, _, tool_mod = _load_bundle_modules()

    fake_base_py = [{"path": str(clean_py), "version": (3, 11, 11), "version_str": "3.11.11", "label": "Py311"}]
    dlg_conda = tool_mod._EnvSetupDialog(
        base_repo_path=str(_REPO_ROOT),
        initial_env_dir=str(mixed_dir),
        base_pythons=fake_base_py,
    )
    assert not dlg_conda.recreate_checkbox.isEnabled()
    assert not dlg_conda.recreate_checkbox.isChecked()
    assert "Conda environment" in dlg_conda.status_label.text()
    dlg_conda.close()

    # Contaminated isolated venv -> dialog warns and allows auto_recreate
    bad_venv_dir, _, _ = _make_env("bad_isolated_venv", pkgs={"scipy": "1.16.0"})
    dlg_bad_venv = tool_mod._EnvSetupDialog(
        base_repo_path=str(_REPO_ROOT),
        initial_env_dir=str(bad_venv_dir),
        base_pythons=fake_base_py,
        auto_recreate=True,
    )
    assert dlg_bad_venv.recreate_checkbox.isEnabled()
    assert dlg_bad_venv.recreate_checkbox.isChecked()
    assert "contaminated venv" in dlg_bad_venv.status_label.text().lower()
    dlg_bad_venv.close()


if "session" in globals():
    run_chimerax_stress_suite(globals()["session"])
