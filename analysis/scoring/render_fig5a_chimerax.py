"""Render Main Figure 5 Panels a & b assets using the live ChimeraX-ESM-MSR plugin GUI:
  1. fig5a_2d1u_wt_screen.png — zoomed 3D AlphaFold structure of E. coli FecA signaling
     domain (2D1U, 72 aa; homology-restricted MegaScale test set) post-WT-only screening
     with PRGn backbone coloring by per-position best additive ddG, top 5 non-Cys/Pro
     stabilizing single mutants (>= +0.75 kcal/mol), and nearby contacting WT residues (3.5 A).
  2. fig5b_gui_panel.png — crisp 3x HiDPI (>=500 dpi at Nature Methods print width), unclipped
     capture of the Visualization GUI tab showing the exact active configuration (backbone
     coloring, filters, thresholds, nearby contacts, Ranked Results, and rendering styles).

Run full 3D + GUI (interactive display):
    DISPLAY=:0 QT_SCALE_FACTOR=3 chimerax --script analysis/scoring/render_fig5a_chimerax.py

Run headless GUI-only HiDPI capture (reuses existing 3D render):
    env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen QT_SCALE_FACTOR=3 \
      FIG5_GUI_ONLY=1 chimerax --offscreen --exit --script analysis/scoring/render_fig5a_chimerax.py
"""
import importlib.util
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path
import numpy as np
from chimerax.core.commands import run
from Qt.QtCore import QCoreApplication, Qt
from Qt.QtWidgets import QApplication, QLabel, QWidget

REPO = Path(os.environ.get("ESM_MSR_REPO", Path.cwd())).expanduser()
_MSR_ROOT = Path(os.environ.get("MSR_ROOT", REPO)).expanduser()
_EXTRA_BASE = (
    Path(os.environ["MSR_EXTRA_RESULTS_DIR"]).expanduser()
    if "MSR_EXTRA_RESULTS_DIR" in os.environ
    else (_MSR_ROOT / "external_results")
)
if not _EXTRA_BASE.is_dir():
    _ALT_EXTRA = REPO.parent / "external_results"
    _EXTRA_BASE = _ALT_EXTRA if _ALT_EXTRA.is_dir() else (REPO / "analysis/results")
OUT_DIR = _EXTRA_BASE / "10_inference_resources"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ERR_LOG = OUT_DIR / ".render_fig5a_err.txt"

_PDB_CANDIDATES = [
    Path(os.environ["MSR_TSUBOYAMA_PDB_DIR"]).expanduser() / "2D1U.pdb" if "MSR_TSUBOYAMA_PDB_DIR" in os.environ else None,
    REPO / "data/tsuboyama/AlphaFold_model_PDBs/2D1U.pdb",
    _MSR_ROOT / "data/tsuboyama/AlphaFold_model_PDBs/2D1U.pdb",
]
PDB = next((p for p in _PDB_CANDIDATES if p is not None and p.exists()), _PDB_CANDIDATES[1])
CSV = Path(os.environ["FIG5_CSV"]) if "FIG5_CSV" in os.environ else (OUT_DIR / "fig5a_2d1u_wt_singles.csv")
OUT_3D = OUT_DIR / "fig5a_2d1u_wt_screen.png"
OUT_GUI = OUT_DIR / "fig5b_gui_panel.png"
OUT_COORDS = OUT_DIR / "fig5a_2d1u_callout_coords.json"
GUI_ONLY = os.environ.get("FIG5_GUI_ONLY", "0").strip().lower() in ("1", "true", "yes")


def pump(sec=0.25):
    t0 = time.time()
    while time.time() - t0 < sec:
        QCoreApplication.processEvents()
        time.sleep(0.02)


def _open_esm_msr_tool(session):
    """Always load the live repository ChimeraX-ESM_MSR source so renders match the working tree."""
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    src_dir = REPO / "ChimeraX-ESM_MSR" / "src"
    pkg_name = "_fig5_esm_msr_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(src_dir)]
    sys.modules[pkg_name] = pkg
    for mod_name in ("parsing", "heatmap", "commands", "tool"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_name}", src_dir / f"{mod_name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{mod_name}"] = mod
        spec.loader.exec_module(mod)
    tool_mod = sys.modules[f"{pkg_name}.tool"]

    class _ShimMainToolWindow:
        def __init__(self, tool_instance, **kwargs):
            self.tool_instance = tool_instance
            self.ui_area = QWidget()
            self.ui_area.resize(524, 1160)

        def manage(self, placement=None, **kwargs):
            self.ui_area.show()

        def cleanup(self):
            self.ui_area.close()

    tool_mod.MainToolWindow = _ShimMainToolWindow
    return tool_mod.ESM_MSR_Tool(session, "ESM_MSR")


try:
    if not GUI_ONLY:
        run(session, "windowsize 1000 1100")
    run(session, f"open {PDB}")
    tool = _open_esm_msr_tool(session)
    pump(0.3)

    # Load live-screened WT-only CSV via the ESM-MSR GUI
    tool.script_output_csv_path_edit.setText(str(CSV))
    tool.predicted_output_path = str(CSV)
    tool._refresh_load_last_output_button()
    tool.load_last_output_button.click()
    pump(0.4)

    # Configure Tab 2 Visualization settings via GUI widgets
    tool.exclude_mut_cys_checkbox.setChecked(True)
    tool.exclude_mut_pro_checkbox.setChecked(True)
    tool.pos_threshold_spinbox.setValue(0.75)  # Top 5 stabilizing non-C/P positions (full ESM-MSR seed 1): S20F, E46W, D10W, S25I, P62Y
    tool.neg_threshold_spinbox.setValue(-10.0)
    tool.auto_range_checkbox.setChecked(False)
    tool.range_min_spinbox.setValue(-1.2)
    tool.range_max_spinbox.setValue(1.2)
    idx_prgn = tool.palette_combobox.findData("purple_white_green")
    tool.palette_combobox.setCurrentIndex(idx_prgn)
    tool.color_backbone_checkbox.setChecked(True)
    tool.mut_color_edit.setText("")  # blank = color by PRGn score (vivid green for >= +0.75 kcal/mol)

    # Enable GUI "Nearby atoms within" contacting-residue visualization (3.5 A, exclude backbone)
    # Uses the default "orange" Near Atom color (high contrast against PRGn purple/green).
    tool.show_nearby_checkbox.setChecked(True)
    tool.nearby_distance_spinbox.setValue(3.5)
    tool.exclude_nearby_backbone_checkbox.setChecked(True)
    assert tool.nearby_atom_color_edit.text().strip() == "orange", (
        f"Expected default Near Atom color 'orange', got {tool.nearby_atom_color_edit.text()!r}"
    )
    tool.nearby_res_color_edit.setText("grey")
    tool.nearby_res_alpha_spinbox.setValue(50)
    tool.update_viz_button.click()
    pump(0.5)

    # ---- 1. High-resolution 3D structure render filling the canvas generously ----
    if not GUI_ONLY:
        run(session, "set bgColor white; lighting soft; graphics silhouettes true width 1.9")
        run(session, "size #2 stickRadius 0.28")

        run(session, "view orient")
        run(session, "turn y 9; turn x -11")
        run(session, "view #1/A pad 0.05")
        run(session, "zoom 1.08")
        run(session, "move y -1.1")

        # Clean colorbar key + subtle specimen tag along bottom margin (callout labels added cleanly in matplotlib)
        run(session, "2dlabels delete all")
        run(session, "key #762a83:-1.2 white:0.0 #1b7837:+1.2 pos 0.04,0.045 size 0.44,0.033 fontSize 20")
        run(session, '2dlabels create ddg_unit text "Predicted ΔΔG (kcal/mol)" xpos 0.04 ypos 0.092 size 18 bold true color #222222')
        run(session, '2dlabels create prot_id text "FecA domain (2D1U, 72 aa)" xpos 0.52 ypos 0.036 size 18 bold true color #444444')
        pump(0.3)

        # Record projected normalized image coordinates (0..1 from top-left) of each displayed mutant sidechain
        try:
            cam = session.main_view.camera
            mut_models = [m for m in session.models.list() if m.id_string == "2"]
            coords_out = {}
            if mut_models:
                mm = mut_models[0]
                target_res = {20: "S20F", 46: "E46W", 10: "D10W", 25: "S25I", 62: "P62Y"}
                for r in mm.residues:
                    if r.number in target_res:
                        sc = [a.scene_coord for a in r.atoms if a.name not in ("N", "CA", "C", "O", "OXT") and not a.name.startswith("H")]
                        if not sc:
                            sc = [a.scene_coord for a in r.atoms if a.name == "CA"]
                        pt = np.mean(sc, axis=0)
                        v_pt = session.main_view.camera.view_position(0).inverse() * pt if hasattr(cam, "view_position") else cam.position.inverse() * pt
                        coords_out[target_res[r.number]] = [round(float(x), 3) for x in v_pt]
            OUT_COORDS.write_text(json.dumps(coords_out, indent=2))
        except Exception as e_proj:
            ERR_LOG.write_text(f"proj err: {e_proj}\n")

        run(session, f"save {OUT_3D} width 2000 height 2200 supersample 3")
        print("SAVED_3D:", OUT_3D.exists(), OUT_3D.stat().st_size if OUT_3D.exists() else 0, flush=True)

    # ---- 2. Compact, crisp HiDPI (QT_SCALE_FACTOR=3 -> ~530 dpi), unclipped Visualization GUI screenshot ----
    tool.tabs.setCurrentIndex(1)
    tool.prediction_output_label.setVisible(False)
    tool.tab_viz.layout().setSpacing(4)
    tool.tab_viz.layout().setContentsMargins(4, 3, 4, 3)
    ui = tool.tool_window.ui_area
    ui.setStyleSheet(
        "QGroupBox { margin-top: 8px; padding-top: 4px; font-weight: bold; } "
        "QGroupBox::title { subcontrol-origin: margin; left: 6px; padding: 0 3px; } "
        "QWidget { font-size: 13px; }"
    )
    # Lift inline 11px helper/header labels to 12.5px (>= 5.0 pt at 180 mm Nature Methods print width)
    tool.results_count_label.setStyleSheet("color: #555555; font-size: 12.5px;")
    for child_lbl in tool.tab_viz.findChildren(QLabel):
        ss = child_lbl.styleSheet() or ""
        if "font-size: 11px" in ss:
            child_lbl.setStyleSheet(ss.replace("font-size: 11px", "font-size: 12.5px"))
    pump(0.15)
    tool.results_table.resizeColumnsToContents()
    tool.results_table.horizontalHeader().setStretchLastSection(True)
    tool.results_table.setMinimumHeight(102)
    tool.results_table.setMaximumHeight(112)
    tool.tab_viz_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    tool.tab_viz_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    pump(0.2)
    tool.tab_viz.adjustSize()
    sh = tool.tab_viz.sizeHint()
    target_w = max(522, sh.width() + 24)
    target_h = sh.height() + 144
    ui.setMinimumSize(target_w, target_h)
    ui.resize(target_w, target_h)
    pump(0.25)
    v_ov = tool.tab_viz_scroll.verticalScrollBar().maximum()
    h_ov = tool.tab_viz_scroll.horizontalScrollBar().maximum()
    if v_ov > 0 or h_ov > 0:
        target_w += h_ov + (4 if h_ov else 0)
        target_h += v_ov + (4 if v_ov else 0)
        ui.setMinimumSize(target_w, target_h)
        ui.resize(target_w, target_h)
        pump(0.25)
    pix = ui.grab()
    pix.save(str(OUT_GUI))
    print(
        "SAVED_GUI:", OUT_GUI.exists(), OUT_GUI.stat().st_size if OUT_GUI.exists() else 0,
        f"logical={target_w}x{target_h}", f"px={pix.width()}x{pix.height()}", f"dpr={pix.devicePixelRatio()}",
        flush=True,
    )

    # ---- 3. Optional 2D single-mutant landscape export (Extended Data Fig. 7) ----
    if os.environ.get("FIG5_EXPORT_ED7", os.environ.get("FIG5_EXPORT_ED6", "0")).strip().lower() in ("1", "true", "yes"):
        import shutil as _shutil
        heatmap_mod = sys.modules["_fig5_esm_msr_pkg.heatmap"]
        hm_title = "FecA Signaling Domain (2D1U, Chain A, 72 aa) \u2014 ESM-MSR Single-Mutant Landscape"
        supp_png = REPO / "analysis/results/00_supplementary_figs/_chimerax_2d1u_singles_landscape.png"
        supp_pdf = REPO / "analysis/results/00_supplementary_figs/_chimerax_2d1u_singles_landscape.pdf"
        ed_png = REPO / "analysis/results/00_extended_data_figs/extended_data_fig7.png"
        heatmap_mod.export_mutational_heatmap(
            str(CSV), str(supp_png), title=hm_title,
            palette_key="purple_white_green", vmin=-1.2, vmax=1.2, chain="A", dpi=300,
        )
        heatmap_mod.export_mutational_heatmap(
            str(CSV), str(supp_pdf), title=hm_title,
            palette_key="purple_white_green", vmin=-1.2, vmax=1.2, chain="A", dpi=300,
        )
        ed_png.parent.mkdir(parents=True, exist_ok=True)
        _shutil.copy2(supp_png, ed_png)
        print("SAVED_ED7:", ed_png.exists(), ed_png.stat().st_size if ed_png.exists() else 0, flush=True)
except Exception:
    ERR_LOG.write_text(traceback.format_exc())
    traceback.print_exc()
finally:
    run(session, "exit")
