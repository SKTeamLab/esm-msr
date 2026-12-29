# vim: set expandtab shiftwidth=4 softtabstop=4:
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
from collections import defaultdict

import numpy as np

from chimerax.ui import MainToolWindow
from chimerax.core.tools import ToolInstance
from chimerax.core.commands import run
from chimerax.atomic import Structure, Residue, PseudobondGroup, selected_atoms

from Qt.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QPushButton, QLabel,
    QFileDialog, QLineEdit, QFrame, QGroupBox, QCheckBox, QSpinBox,
    QDoubleSpinBox, QComboBox, QTabWidget, QRadioButton, QButtonGroup,
    QScrollArea, QProgressBar, QColorDialog, QMessageBox, QSizePolicy,
    QPlainTextEdit, QTableWidget, QTableWidgetItem, QAbstractItemView,
    QHeaderView, QApplication, QDialog,
)
from Qt.QtCore import Qt, QProcess, QSettings, QProcessEnvironment, QTimer
from Qt.QtGui import QColor, QIcon, QPixmap

from .commands import (
    EPISTASIS_PBG_NAME,
    LEGEND_LABEL_PREFIX,
    ONE_TO_THREE_LETTER_AA,
    RANKED_PAIRS_PBG_NAME,
    SCORE_ATTRIBUTE_NAME,
    apply_swapaa,
    build_key_command,
    build_residue_lookup,
    chimerax_path,
    clear_esm_msr_color_key,
    clear_esm_msr_legend_labels,
    clear_esm_msr_pbonds,
    compute_score_range,
    create_mutated_clone,
    get_session_state,
    get_spec,
    hide_nmr_sibling_submodels,
    interpolate_palette_rgba,
    isolate_ranked_pair,
    model_needs_mmcif_export,
    render_top_m_pairs,
    restore_nmr_sibling_submodels,
    set_residue_scores,
    show_all_ranked_pairs,
)
from .heatmap import export_mutational_heatmap, export_pair_legend_card
from .parsing import (
    AUTO_PORTABLE_PYTHON_SENTINEL,
    BASE_MODEL_SPECS,
    COLOR_PALETTES,
    DEFAULT_HF_LORA_REPO,
    DEFAULT_PALETTE_KEY,
    PORTABLE_PYTHON_VERSION,
    PYTORCH_BACKENDS,
    _find_python_in_env_dir,
    classify_env_import_error,
    detect_chimerax_python,
    detect_installed_base_repo,
    detect_local_base_model_cache,
    detect_pytorch_backend_recommendation,
    discover_base_pythons,
    discover_python_environments,
    fetch_hf_lora_catalog,
    format_res_pos,
    get_color_palette,
    get_portable_python_asset,
    infer_backbone_from_hf_uri,
    inspect_python_env_health,
    inspect_python_env_packages,
    is_conda_env_dir,
    is_esmc_backbone_name,
    is_valid_esm_msr_repo,
    normalize_backbone_name,
    normalize_icode,
    combinatorial_space_size,
    format_backbone_mutations,
    parse_backbone_mutations,
    parse_combinatorial_positions,
    parse_download_done_line,
    parse_esm_msr_csv,
    parse_mut_string,
    parse_setup_done_line,
    parse_setup_progress_line,
    parse_tqdm_progress,
    parse_worker_event_line,
    read_hparams_backbone,
    read_hparams_lora_alphas,
    resolve_python_command,
    resolve_user_path,
    select_top_m_pairs,
)


def _qt_enum(cls, group_name, member_name):
    """Return Qt6 scoped enum (cls.Group.Member) with Qt5 unscoped fallback."""
    group = getattr(cls, group_name, None)
    if group is not None and hasattr(group, member_name):
        return getattr(group, member_name)
    return getattr(cls, member_name)


_FRAME_HLINE = _qt_enum(QFrame, "Shape", "HLine")
_FRAME_NOFRAME = _qt_enum(QFrame, "Shape", "NoFrame")
_FRAME_SUNKEN = _qt_enum(QFrame, "Shadow", "Sunken")
_PROC_NOT_RUNNING = _qt_enum(QProcess, "ProcessState", "NotRunning")
_PROC_MERGED = _qt_enum(QProcess, "ProcessChannelMode", "MergedChannels")
_PROC_NORMAL_EXIT = _qt_enum(QProcess, "ExitStatus", "NormalExit")
_SIZE_EXPANDING = _qt_enum(QSizePolicy, "Policy", "Expanding")
_SIZE_FIXED = _qt_enum(QSizePolicy, "Policy", "Fixed")
_COMBO_ADJUST_MIN = _qt_enum(QComboBox, "SizeAdjustPolicy", "AdjustToMinimumContentsLengthWithIcon")
_NO_EDIT_TRIGGERS = _qt_enum(QAbstractItemView, "EditTrigger", "NoEditTriggers")
_SELECT_ROWS = _qt_enum(QAbstractItemView, "SelectionBehavior", "SelectRows")
_SINGLE_SELECTION = _qt_enum(QAbstractItemView, "SelectionMode", "SingleSelection")
_USER_ROLE = _qt_enum(Qt, "ItemDataRole", "UserRole")
_ALIGN_RIGHT = _qt_enum(Qt, "AlignmentFlag", "AlignRight")
_ALIGN_VCENTER = _qt_enum(Qt, "AlignmentFlag", "AlignVCenter")
_ALIGN_CENTER = _qt_enum(Qt, "AlignmentFlag", "AlignCenter")
_WRAP_WIDGET_WIDTH = _qt_enum(QPlainTextEdit, "LineWrapMode", "WidgetWidth")
_RESIZE_TO_CONTENTS = _qt_enum(QHeaderView, "ResizeMode", "ResizeToContents")
_RESIZE_INTERACTIVE = _qt_enum(QHeaderView, "ResizeMode", "Interactive")
_SORT_ASCENDING = _qt_enum(Qt, "SortOrder", "AscendingOrder")
_ECHO_PASSWORD = _qt_enum(QLineEdit, "EchoMode", "Password")
_DIALOG_ACCEPTED = _qt_enum(QDialog, "DialogCode", "Accepted")
_MSGBOX_YES = _qt_enum(QMessageBox, "StandardButton", "Yes")
_MSGBOX_NO = _qt_enum(QMessageBox, "StandardButton", "No")

_MAX_TABLE_ROWS = 200
_MAX_LOG_LINES = 2000

_AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    # Common non-canonical / protonation-state variants repaired by PDBFixer
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "SEC": "C", "PYL": "K",
    "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}

_STATUS_STYLES = {
    "info": "color: #222222;",
    "success": "color: #1b7a3d; font-weight: bold;",
    "warning": "color: #9a6700; font-weight: bold;",
    "error": "color: #c62828; font-weight: bold;",
}


class _NumericTableWidgetItem(QTableWidgetItem):
    """QTableWidgetItem subclass that sorts numeric columns numerically (missing values last)."""

    def __init__(self, text: str, sort_val=None):
        super().__init__(text)
        self._sort_val = sort_val

    def __lt__(self, other):
        if isinstance(other, _NumericTableWidgetItem):
            a = self._sort_val
            b = other._sort_val
            a_ok = a is not None and (not isinstance(a, float) or np.isfinite(a))
            b_ok = b is not None and (not isinstance(b, float) or np.isfinite(b))
            if a_ok and b_ok:
                return a < b
            if a_ok != b_ok:
                return a_ok
        return super().__lt__(other)


def _make_color_swatch_icon(hex_color: str, size: int = 10) -> QIcon:
    pix = QPixmap(size, size)
    c = QColor(hex_color)
    pix.fill(c if c.isValid() else QColor("#0072B2"))
    return QIcon(pix)


class _HFLoRADownloadDialog(QDialog):
    """Modal picker to browse and download LoRA checkpoints from HuggingFace directly into LoRA_models/."""

    def __init__(self, parent=None, base_repo_path: str = "", default_repo: str = DEFAULT_HF_LORA_REPO, auto_fetch: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Download LoRA Checkpoints from HuggingFace")
        self.setMinimumWidth(480)
        self._base_repo_path = base_repo_path or ""
        self._groups = []
        self.action_mode = ""  # "download" or "use_existing"
        self.existing_checkpoint_path = ""

        layout = QVBoxLayout()
        layout.setSpacing(8)
        self.setLayout(layout)

        intro = QLabel(
            "Browse and download ESM-MSR / ESMC-MSR LoRA weights from HuggingFace Hub. "
            "Downloaded checkpoints are saved locally and selected automatically."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #444444; font-size: 11px;")
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(6)

        repo_row = QHBoxLayout()
        self.repo_edit = QLineEdit(default_repo or DEFAULT_HF_LORA_REPO)
        self.repo_edit.setPlaceholderText("owner/repo (e.g. sareeves96/esm-msr)")
        repo_row.addWidget(self.repo_edit, stretch=1)
        self.fetch_button = QPushButton("Fetch List")
        self.fetch_button.clicked.connect(self._fetch_catalog)
        repo_row.addWidget(self.fetch_button)
        form.addRow("HF Repository:", repo_row)

        self.bundle_combo = QComboBox()
        self.bundle_combo.currentIndexChanged.connect(self._on_bundle_changed)
        form.addRow("Model Bundle:", self.bundle_combo)

        self.seed_combo = QComboBox()
        self.seed_combo.currentIndexChanged.connect(self._refresh_local_status)
        form.addRow("Select Seed:", self.seed_combo)

        self.all_seeds_checkbox = QCheckBox("Download all seeds in bundle (recommended)")
        self.all_seeds_checkbox.setChecked(True)
        form.addRow("", self.all_seeds_checkbox)

        dest_row = QHBoxLayout()
        default_dest = self._default_dest_for_repo(self.repo_edit.text().strip())
        self.dest_dir_edit = QLineEdit(default_dest)
        self.dest_dir_edit.setPlaceholderText("Blank = <Base Repo Dir>/LoRA_models/<repo>")
        self.dest_dir_edit.textChanged.connect(self._refresh_local_status)
        dest_row.addWidget(self.dest_dir_edit, stretch=1)
        dest_browse = QPushButton("Browse...")
        dest_browse.clicked.connect(self._browse_dest)
        dest_row.addWidget(dest_browse)
        form.addRow("Save to Folder:", dest_row)

        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(_ECHO_PASSWORD)
        self.token_edit.setPlaceholderText("Optional (only needed for private/gated repos)")
        form.addRow("HF Token:", self.token_edit)

        layout.addLayout(form)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #444444; font-size: 11px;")
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.use_existing_button = QPushButton("Use Existing")
        self.use_existing_button.setVisible(False)
        self.use_existing_button.clicked.connect(self._accept_existing)
        btn_row.addWidget(self.use_existing_button)

        self.download_button = QPushButton("Download && Select")
        self.download_button.setStyleSheet("font-weight: bold;")
        self.download_button.clicked.connect(self._accept_download)
        btn_row.addWidget(self.download_button)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        if auto_fetch:
            self._fetch_catalog()

    def _default_dest_for_repo(self, repo_id: str) -> str:
        repo_short = repo_id.split("/")[-1] if "/" in repo_id else (repo_id or "esm-msr")
        if self._base_repo_path and os.path.isdir(self._base_repo_path):
            return os.path.normpath(os.path.join(self._base_repo_path, "LoRA_models", repo_short))
        return ""

    def _browse_dest(self):
        start_dir = self.dest_dir_edit.text().strip() or self._base_repo_path
        folder = QFileDialog.getExistingDirectory(self, "Select Destination Folder for LoRA Weights", start_dir)
        if folder:
            self.dest_dir_edit.setText(os.path.normpath(folder))

    def _fetch_catalog(self):
        repo_id = self.repo_edit.text().strip()
        token = self.token_edit.text().strip()
        self.status_label.setText(f"Querying HuggingFace Hub for '{repo_id}'...")
        QApplication.processEvents()
        groups, err = fetch_hf_lora_catalog(repo_id=repo_id, token=token)
        self._groups = groups
        self.bundle_combo.blockSignals(True)
        self.bundle_combo.clear()
        for g in groups:
            self.bundle_combo.addItem(g["label"], g)
        self.bundle_combo.blockSignals(False)

        if groups:
            self.bundle_combo.setCurrentIndex(0)
            self._on_bundle_changed(0)
            self.dest_dir_edit.setText(self._default_dest_for_repo(repo_id))
            if err:
                self.status_label.setText(err)
                self.status_label.setStyleSheet("color: #9a6700; font-size: 11px;")
            else:
                self.status_label.setText(f"Found {len(groups)} LoRA bundle(s) in '{repo_id}'.")
                self.status_label.setStyleSheet("color: #1b7a3d; font-size: 11px;")
        else:
            self.seed_combo.clear()
            self.status_label.setText(err or f"No LoRA checkpoints found in '{repo_id}'.")
            self.status_label.setStyleSheet("color: #c62828; font-size: 11px;")
        self._refresh_local_status()

    def _on_bundle_changed(self, idx: int):
        self.seed_combo.blockSignals(True)
        self.seed_combo.clear()
        if 0 <= idx < len(self._groups):
            g = self._groups[idx]
            for s in g["seeds"]:
                self.seed_combo.addItem(s, s)
            default_idx = self.seed_combo.findData("lora_seed1.safetensors")
            if default_idx >= 0:
                self.seed_combo.setCurrentIndex(default_idx)
        self.seed_combo.blockSignals(False)
        self._refresh_local_status()

    def _selected_group(self):
        idx = self.bundle_combo.currentIndex()
        if 0 <= idx < len(self._groups):
            return self._groups[idx]
        return None

    def _refresh_local_status(self):
        g = self._selected_group()
        seed = self.seed_combo.currentData() or self.seed_combo.currentText().strip()
        dest_root = self.dest_dir_edit.text().strip()
        existing = ""
        if g and seed and dest_root:
            sub = g.get("subfolder") or ""
            cand = os.path.join(dest_root, sub, seed) if sub else os.path.join(dest_root, seed)
            if os.path.isfile(cand):
                existing = os.path.normpath(cand)
        self.existing_checkpoint_path = existing
        self.use_existing_button.setVisible(bool(existing))
        self.download_button.setEnabled(bool(self.repo_edit.text().strip()))
        if existing:
            self.status_label.setText(f"Already downloaded at '{existing}'. Click 'Use Existing' or re-download.")
            self.status_label.setStyleSheet("color: #1b7a3d; font-size: 11px;")

    def _accept_existing(self):
        if self.existing_checkpoint_path and os.path.isfile(self.existing_checkpoint_path):
            self.action_mode = "use_existing"
            self.accept()

    def _accept_download(self):
        self.action_mode = "download"
        self.accept()

    def get_request(self) -> dict:
        g = self._selected_group() or {}
        return {
            "action_mode": self.action_mode,
            "existing_checkpoint_path": self.existing_checkpoint_path,
            "repo_id": self.repo_edit.text().strip() or DEFAULT_HF_LORA_REPO,
            "subfolder": str(g.get("subfolder") or ""),
            "seed_filename": self.seed_combo.currentData() or self.seed_combo.currentText().strip() or None,
            "all_seeds": self.all_seeds_checkbox.isChecked(),
            "local_dir": self.dest_dir_edit.text().strip() or None,
            "hf_token": self.token_edit.text().strip() or None,
        }


class _EnvSetupDialog(QDialog):
    """Modal one-click setup dialog to create an isolated msr_venv and install PyTorch + ESM-MSR."""

    def __init__(
        self,
        parent=None,
        base_repo_path: str = "",
        initial_env_dir: str = "",
        backend_recommendation: dict = None,
        base_pythons: list = None,
        auto_recreate: bool = False,
        issue_banner: str = "",
    ):
        super().__init__(parent)
        self.setWindowTitle("Set Up ESM-MSR Python Environment")
        self.setMinimumWidth(570)
        self._env_dir_edited = False
        self._issue_banner = (issue_banner or "").strip()

        rec = backend_recommendation if backend_recommendation is not None else detect_pytorch_backend_recommendation()
        self._backend_rec = rec
        pythons = base_pythons if base_pythons is not None else discover_base_pythons()
        self._base_pythons = list(pythons)

        portable_size_mb = None
        for info in self._base_pythons:
            if info.get("is_portable_auto") and info.get("size_mb") is not None:
                portable_size_mb = float(info["size_mb"])
                break
        if portable_size_mb is None:
            asset = get_portable_python_asset()
            portable_size_mb = float(asset["size_mb"]) if asset and asset.get("size_mb") is not None else 25.0
        self._portable_size_label = f"~{portable_size_mb:.0f} MB"

        layout = QVBoxLayout()
        layout.setSpacing(8)
        self.setLayout(layout)

        intro = QLabel(
            "Automatically creates an isolated Python 3.11/3.12 virtual environment (msr_venv) — "
            f"using ChimeraX's Python or an auto-downloaded portable Python 3.11 ({self._portable_size_label}) — and "
            "installs PyTorch + ESM-MSR. No terminal or system Python install needed."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #444444; font-size: 11px;")
        self.intro_label = intro
        layout.addWidget(intro)

        if self._issue_banner:
            warn_lbl = QLabel(self._issue_banner)
            warn_lbl.setWordWrap(True)
            warn_lbl.setStyleSheet(
                "background-color: #fff8e1; border: 1px solid #f0c36d; border-radius: 4px; "
                "color: #7c5200; font-size: 11px; padding: 6px 8px;"
            )
            self.issue_banner_label = warn_lbl
            layout.addWidget(warn_lbl)

        form = QFormLayout()
        form.setSpacing(6)

        repo_row = QHBoxLayout()
        self.repo_edit = QLineEdit(base_repo_path or "")
        self.repo_edit.setPlaceholderText("Path to esm-msr repository root (contains pyproject.toml)")
        self.repo_edit.textChanged.connect(self._on_repo_changed)
        repo_row.addWidget(self.repo_edit, stretch=1)
        repo_browse = QPushButton("Browse...")
        repo_browse.clicked.connect(self._browse_repo)
        repo_row.addWidget(repo_browse)
        form.addRow("Base Repo Dir:", repo_row)

        env_row = QHBoxLayout()
        default_env = initial_env_dir or self._default_env_dir(base_repo_path)
        self.env_dir_edit = QLineEdit(default_env)
        self.env_dir_edit.setPlaceholderText("Folder for isolated msr_venv")
        self.env_dir_edit.textEdited.connect(self._on_env_edited)
        self.env_dir_edit.textChanged.connect(self._refresh_validation)
        env_row.addWidget(self.env_dir_edit, stretch=1)
        env_browse = QPushButton("Browse...")
        env_browse.clicked.connect(self._browse_env_dir)
        env_row.addWidget(env_browse)
        form.addRow("Install Env To:", env_row)

        py_row = QHBoxLayout()
        self.base_python_combo = QComboBox()
        self.base_python_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.base_python_combo.setMinimumContentsLength(18)
        for info in self._base_pythons:
            self.base_python_combo.addItem(info["label"], info["path"])
        if not self._base_pythons:
            self.base_python_combo.addItem("No Python 3.11–3.12 detected — click Browse...", "")
        self.base_python_combo.currentIndexChanged.connect(self._refresh_validation)
        py_row.addWidget(self.base_python_combo, stretch=1)
        py_browse = QPushButton("Browse...")
        py_browse.clicked.connect(self._browse_base_python)
        py_row.addWidget(py_browse)
        form.addRow("Base Python:", py_row)

        self.backend_combo = QComboBox()
        self.backend_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        avail_keys = rec.get("available_backends") or ["cu128", "cu126", "cu124", "cpu"]
        for key in avail_keys:
            spec = PYTORCH_BACKENDS.get(key)
            if spec:
                suffix = " [Recommended]" if key == rec.get("backend") else ""
                self.backend_combo.addItem(f"{spec['label']}{suffix}", key)
        rec_idx = self.backend_combo.findData(rec.get("backend"))
        if rec_idx >= 0:
            self.backend_combo.setCurrentIndex(rec_idx)
        self.backend_combo.currentIndexChanged.connect(self._refresh_hw_label)
        form.addRow("PyTorch Backend:", self.backend_combo)

        self.hw_label = QLabel("")
        self.hw_label.setWordWrap(True)
        self.hw_label.setStyleSheet("color: #1b5e20; font-size: 11px;")
        form.addRow("", self.hw_label)

        self.skip_venv_checkbox = QCheckBox("Install into existing environment (skip creating a new venv)")
        self.skip_venv_checkbox.setChecked(False)
        self.skip_venv_checkbox.toggled.connect(self._on_skip_venv_toggled)
        form.addRow("", self.skip_venv_checkbox)

        self.recreate_checkbox = QCheckBox("Recreate environment from scratch if folder already exists")
        self.recreate_checkbox.setChecked(bool(auto_recreate))
        self.recreate_checkbox.toggled.connect(self._on_recreate_toggled)
        form.addRow("", self.recreate_checkbox)

        layout.addLayout(form)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #444444; font-size: 11px;")
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.install_button = QPushButton("Install Environment")
        self.install_button.setStyleSheet("font-weight: bold;")
        self.install_button.clicked.connect(self.accept)
        btn_row.addWidget(self.install_button)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        self._refresh_hw_label()
        self._refresh_validation()

    @staticmethod
    def _default_env_dir(repo_path: str) -> str:
        clean = (repo_path or "").strip()
        if clean and os.path.isdir(clean) and os.access(clean, os.W_OK):
            return os.path.normpath(os.path.join(clean, "msr_venv"))
        return os.path.normpath(os.path.join(os.path.expanduser("~"), ".esm_msr", "msr_venv"))

    def _on_repo_changed(self, text: str):
        if not self._env_dir_edited:
            self.env_dir_edit.setText(self._default_env_dir(text))
        self._refresh_validation()

    def _on_env_edited(self, _text: str):
        self._env_dir_edited = True

    def _on_skip_venv_toggled(self, checked: bool):
        if checked and self.recreate_checkbox.isChecked():
            self.recreate_checkbox.setChecked(False)
        self.recreate_checkbox.setEnabled(not checked)
        self._refresh_validation()

    def _on_recreate_toggled(self, checked: bool):
        if checked and self.skip_venv_checkbox.isChecked():
            self.skip_venv_checkbox.setChecked(False)
        self._refresh_validation()

    def _browse_repo(self):
        start = self.repo_edit.text().strip() or os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(self, "Select esm-msr Repository Root", start)
        if folder:
            folder = os.path.normpath(folder)
            if not is_valid_esm_msr_repo(folder):
                parent_cand = os.path.dirname(folder)
                if is_valid_esm_msr_repo(parent_cand):
                    folder = os.path.normpath(parent_cand)
            self.repo_edit.setText(folder)

    def _browse_env_dir(self):
        start = self.env_dir_edit.text().strip() or self.repo_edit.text().strip() or os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(self, "Select Target Folder for msr_venv", start)
        if folder:
            self._env_dir_edited = True
            self.env_dir_edit.setText(os.path.normpath(folder))

    def _browse_base_python(self):
        filt = "Python Executable (python.exe python*.exe);;All Files (*)" if platform.system() == "Windows" else "All Files (*)"
        fp, _ = QFileDialog.getOpenFileName(self, "Select Python 3.11 or 3.12 Executable", os.path.expanduser("~"), filt)
        if fp:
            norm = os.path.normpath(fp)
            idx = self.base_python_combo.findData(norm)
            if idx < 0:
                self.base_python_combo.insertItem(0, f"Custom — {norm}", norm)
                idx = 0
            self.base_python_combo.setCurrentIndex(idx)

    def _refresh_hw_label(self):
        bkey = str(self.backend_combo.currentData() or "cpu")
        spec = PYTORCH_BACKENDS.get(bkey, PYTORCH_BACKENDS["cpu"])
        hw = self._backend_rec.get("hardware_summary", "")
        self.hw_label.setText(
            f"{hw}  |  Est. download: {spec['approx_size']} (~2–5 min; cancel anytime with STOP)."
        )

    def _refresh_validation(self):
        repo = self.repo_edit.text().strip()
        env_dir = self.env_dir_edit.text().strip()
        base_py = str(self.base_python_combo.currentData() or "").strip()
        errs = []
        if not repo or not is_valid_esm_msr_repo(repo) or not os.path.isfile(os.path.join(repo, "pyproject.toml")):
            errs.append("Select a valid esm-msr repository folder containing pyproject.toml and src/esm_msr/inference.py.")
        if not env_dir:
            errs.append("Specify a target folder for msr_venv.")
        elif self.skip_venv_checkbox.isChecked() and not _find_python_in_env_dir(os.path.expanduser(env_dir)):
            errs.append("Existing environment folder does not contain a Python executable.")
        is_portable_auto = base_py == AUTO_PORTABLE_PYTHON_SENTINEL
        if not base_py or (not is_portable_auto and not os.path.isfile(base_py)):
            errs.append("Select a compatible Python 3.11 or 3.12 interpreter (Browse...).")

        if errs:
            self.status_label.setText(" • ".join(errs))
            self.status_label.setStyleSheet("color: #c62828; font-size: 11px;")
            self.install_button.setEnabled(False)
        else:
            exp_env_dir = os.path.expanduser(env_dir)
            existing_py = _find_python_in_env_dir(exp_env_dir) if os.path.isdir(exp_env_dir) else None
            is_conda_target = is_conda_env_dir(exp_env_dir) if os.path.isdir(exp_env_dir) else False
            if is_conda_target:
                if self.recreate_checkbox.isChecked():
                    self.recreate_checkbox.blockSignals(True)
                    self.recreate_checkbox.setChecked(False)
                    self.recreate_checkbox.blockSignals(False)
                self.recreate_checkbox.setEnabled(False)
            elif not self.skip_venv_checkbox.isChecked():
                self.recreate_checkbox.setEnabled(True)

            target_health = inspect_python_env_health(existing_py) if existing_py else None
            if is_conda_target:
                rec_venv = self._default_env_dir(repo)
                extra = f" ({target_health['summary']})" if target_health and not target_health["healthy"] else ""
                self.status_label.setText(
                    f"Warning: '{env_dir}' is a Conda environment{extra}. Mixing pip into an existing Conda env "
                    f"can corrupt SciPy/OpenMM; prefer an isolated venv folder such as '{rec_venv}'."
                )
                self.status_label.setStyleSheet("color: #9c5700; font-size: 11px;")
            elif existing_py and target_health and not target_health["healthy"]:
                if not self.recreate_checkbox.isChecked() and not self.skip_venv_checkbox.isChecked():
                    self.status_label.setText(
                        f"Contaminated/outdated venv detected at '{env_dir}': {target_health['summary']}. "
                        "Check 'Recreate environment from scratch' above to wipe and rebuild cleanly."
                    )
                    self.status_label.setStyleSheet("color: #9c5700; font-size: 11px;")
                else:
                    self.status_label.setText(
                        f"Will remove contaminated venv '{env_dir}' ({target_health['summary']}) and recreate cleanly."
                    )
                    self.status_label.setStyleSheet("color: #1b7a3d; font-size: 11px;")
            elif existing_py and not self.recreate_checkbox.isChecked():
                self.status_label.setText(
                    f"Existing environment detected at '{env_dir}' — will install/upgrade packages into it."
                )
                self.status_label.setStyleSheet("color: #1b7a3d; font-size: 11px;")
            elif is_portable_auto:
                self.status_label.setText(
                    f"Ready: will auto-download portable Python {PORTABLE_PYTHON_VERSION} ({self._portable_size_label}), "
                    f"create '{env_dir}', and install PyTorch + ESM-MSR. ChimeraX remains responsive."
                )
                self.status_label.setStyleSheet("color: #1b7a3d; font-size: 11px;")
            else:
                self.status_label.setText(
                    f"Ready to create '{env_dir}' and install PyTorch + ESM-MSR. ChimeraX remains responsive while installing."
                )
                self.status_label.setStyleSheet("color: #1b7a3d; font-size: 11px;")
            self.install_button.setEnabled(True)

    def get_request(self) -> dict:
        return {
            "repo_dir": os.path.normpath(os.path.expanduser(self.repo_edit.text().strip())),
            "env_dir": os.path.normpath(os.path.expanduser(self.env_dir_edit.text().strip())),
            "base_python": str(self.base_python_combo.currentData() or "").strip(),
            "backend": str(self.backend_combo.currentData() or "cpu"),
            "skip_venv_create": self.skip_venv_checkbox.isChecked(),
            "recreate": self.recreate_checkbox.isChecked(),
        }


class ESM_MSR_Tool(ToolInstance):

    SESSION_ENDURING = False
    SESSION_SAVE = False
    display_name = "ESM-MSR Predictor & Visualizer"

    def __init__(self, session, tool_registered_name):
        super().__init__(session, tool_registered_name)

        # 1. INITIALIZE SETTINGS
        self.settings = QSettings("ESM_MSR_Tools", "ESM_MSR")

        # 2. LOAD STATE VARIABLES
        self.base_repo_path = str(self.settings.value("base_repo_path", "") or "")
        self._repo_autodetect_source = ""
        if not self.base_repo_path or not is_valid_esm_msr_repo(self.base_repo_path):
            # Scrape repository root from editable checkout, ChimeraX bundle direct_url.json, or common local folders.
            detected_repo, detected_src = detect_installed_base_repo(module_file=__file__)
            if detected_repo:
                self.base_repo_path = detected_repo
                self._repo_autodetect_source = detected_src
                self.settings.setValue("base_repo_path", detected_repo)
        self.python_env = str(self.settings.value("python_env", "") or "")
        self.script_output_csv_path = str(self.settings.value("script_output_csv_path", "") or "")
        self.checkpoint_path = str(self.settings.value("checkpoint_path", "") or "")
        self.config_file = str(self.settings.value("config_file", "") or "")
        self.base_model_loc = str(self.settings.value("base_model_loc", "") or "")
        self.selected_backbone = str(self.settings.value("selected_backbone", "") or "")

        self._closing = False
        self._suppress_model_refresh = False
        self._user_stopped = False
        self._temp_dir_to_cleanup = None
        self._models_added_handler = None
        self._models_removed_handler = None
        self._attr_registered = False
        self._active_task_kind = ""
        self._last_download_result = None
        self._last_setup_result = None
        self._active_setup_env_dir = ""
        self._last_error_summary = ""
        self._last_error_lines = []
        self._active_run_python = ""
        self._runtime_broken_env = ""
        self._runtime_broken_reason = ""

        self.residue_scores_data = {}
        self.all_singles_scores = {}
        self.epistasis_rows = []
        self.last_parsed_csv = None
        self.current_ranked_pairs = []
        self.loaded_csv_path = ""
        self.predicted_output_path = ""
        self.mutated_model_id_strings = []
        self._generated_clone_models = set()
        self.proc = None

        # Opt-in persistent model-cache worker state (default OFF)
        self.worker_proc = None
        self._worker_ready = False
        self._worker_busy = False
        self._worker_identity = None
        self._worker_stdout_buf = ""
        self._worker_job_seq = 0
        self._worker_active_job_id = ""
        self._pending_worker_job = None
        self._worker_state = "empty"
        self._worker_meta = {}
        self._worker_work_root = ""
        self._worker_user_stopped = False
        self._worker_status_note = ""
        self._cache_idle_timer = QTimer()
        self._cache_idle_timer.setSingleShot(True)
        self._cache_idle_timer.timeout.connect(self._on_cache_idle_timeout)

        # CSV capability & two-stage run tracking
        self._available_score_cols = None
        self._available_epi_cols = None
        self._has_singles = True
        self._has_doubles = None
        self._has_any_doubles = None
        self._active_run_output_csv = ""
        self._active_run_model_id = ""
        self._active_run_model_name = ""
        self._active_run_model_obj = None
        self._active_run_chain = ""
        self._last_run_model_id = ""
        self._last_run_model_name = ""
        self._last_run_model_obj = None
        self._last_run_chain = ""
        self._last_run_was_fast_doubles = False
        self._last_run_multi_order = 2
        self._last_run_was_combinatorial = False
        self._last_run_comb_strategy = "deterministic"
        self._auto_select_top_m_on_load = False
        self._current_stage_prefix = ""
        self._discovered_envs = []

        # 3. BUILD THE UI
        self.tool_window = MainToolWindow(self)
        parent = self.tool_window.ui_area
        self._build_ui(parent)
        self.tool_window.manage(None)

        # Apply persisted or smart platform-appropriate compute defaults
        self._init_compute_defaults()

        # 4. POPULATE UI WITH DYNAMIC PATHS & FIRST-RUN AUTO-DETECTION
        self._update_paths_from_base_repo(self.base_repo_path, is_init=True)
        self._auto_select_ready_python_env_on_init()
        if self._repo_autodetect_source and self.base_repo_path:
            self.session.logger.info(
                f"Auto-detected Base Repo Dir '{self.base_repo_path}' via {self._repo_autodetect_source}."
            )
        if self.selected_backbone and hasattr(self, "backbone_combobox"):
            bidx = self.backbone_combobox.findData(self.selected_backbone)
            if bidx >= 0:
                self.backbone_combobox.blockSignals(True)
                self.backbone_combobox.setCurrentIndex(bidx)
                self.backbone_combobox.blockSignals(False)

        # 5. INITIAL PATH VALIDATION & BUTTON STATE
        self._refresh_python_env_status()
        self._validate_file_paths()
        self._sync_default_lora_alphas()
        self._refresh_base_model_status()
        self._update_compute_warning()
        self._update_model_option_states()
        self._refresh_load_last_output_button()
        self._refresh_export_buttons()

        # 6. REGISTER CHIMERAX EVENT HOOKS
        try:
            self._models_added_handler = self.session.triggers.add_handler("add models", self._refresh_models)
            self._models_removed_handler = self.session.triggers.add_handler("remove models", self._refresh_models)
        except Exception as e:
            self.session.logger.warning(f"Could not register model event hooks: {e}")

        # Initial populate
        self._refresh_models()

    # ---------------- Lifecycle Cleanup -----------------
    def delete(self):
        self._closing = True

        # Remove ChimeraX triggers safely
        for attr in ("_models_added_handler", "_models_removed_handler"):
            handler = getattr(self, attr, None)
            if handler is not None:
                try:
                    self.session.triggers.remove_handler(handler)
                except Exception:
                    pass
                setattr(self, attr, None)

        # Stop idle cache timer & terminate any running/cached subprocesses safely
        try:
            self._stop_cache_idle_timer()
        except Exception:
            pass
        try:
            self._stop_prediction_script(silent=True)
        except Exception as e:
            self.session.logger.warning(f"Error stopping prediction process during tool close: {e}")
        try:
            self._shutdown_worker(wait_ms=600, silent=True, reason="tool close")
        except Exception as e:
            self.session.logger.warning(f"Error shutting down cached model worker during tool close: {e}")

        # Clean up ESM-MSR dedicated pseudobond groups, 2D legend labels, and color key
        try:
            clear_esm_msr_pbonds(self.session)
            clear_esm_msr_legend_labels(self.session)
            clear_esm_msr_color_key(self.session)
        except Exception as e:
            self.session.logger.warning(f"Error cleaning up ESM-MSR visuals during tool close: {e}")

        # Clean up temporary directories
        self._cleanup_temp_dir()

        super().delete()

    def _cleanup_temp_dir(self):
        if self._temp_dir_to_cleanup and os.path.isdir(self._temp_dir_to_cleanup):
            try:
                shutil.rmtree(self._temp_dir_to_cleanup)
            except Exception as e:
                self.session.logger.warning(
                    f"Could not remove temporary directory {self._temp_dir_to_cleanup}: {e}"
                )
        self._temp_dir_to_cleanup = None

    # ---------------- Status, Log Console & Messaging Helpers -----------------
    def _set_status(self, message, level="info"):
        if self._closing or not hasattr(self, "status_label"):
            return
        prefix = "Status: " if not message.startswith(("Status:", "Error:", "Warning:")) else ""
        self.status_label.setText(f"{prefix}{message}")
        self.status_label.setStyleSheet(_STATUS_STYLES.get(level, _STATUS_STYLES["info"]))

    def _append_log(self, text):
        if self._closing or not hasattr(self, "log_console"):
            return
        clean = (text or "").rstrip("\r\n")
        if not clean:
            return
        self.log_console.appendPlainText(clean)
        sb = self.log_console.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _toggle_log_console(self, checked):
        self.log_console.setVisible(checked)
        self.clear_log_button.setVisible(checked)
        self.copy_log_button.setVisible(checked)
        self.toggle_log_button.setText("▾ Hide Log Console" if checked else "▸ Show Log Console")

    def _copy_log_console(self):
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.log_console.toPlainText())
            self._set_status("Copied log console text to clipboard.", level="info")

    def _show_warning_dialog(self, title, message):
        """Show a QMessageBox warning only in interactive GUI mode (never blocks headless/offscreen runs)."""
        ui = getattr(self.session, "ui", None)
        is_gui = bool(getattr(ui, "is_gui", False))
        if is_gui and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            parent = getattr(ui, "main_window", None)
            QMessageBox.warning(parent, title, message)

    def _report_error(self, title, message, popup=False):
        ui = getattr(self.session, "ui", None)
        is_interactive_gui = bool(getattr(ui, "is_gui", False)) and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
        if popup and is_interactive_gui:
            # In interactive ChimeraX GUI, session.logger.error() opens ChimeraX's own modal dialog,
            # which would stack a duplicate popup behind QMessageBox.warning(). Log as warning instead.
            self.session.logger.warning(f"{title}: {message}")
        else:
            self.session.logger.error(f"{title}: {message}")
        self._set_status(f"Error: {message}", level="error")
        if popup:
            self._show_warning_dialog(title, message)

    # ---------------- Color Swatch Helper -----------------
    def _create_color_swatch(self, line_edit, default_fallback=""):
        btn = QPushButton("")
        btn.setFixedSize(22, 22)
        btn.setToolTip("Pick a color from a color dialog (clear text box to restore default/score coloring).")

        def _sync_swatch(text=None):
            txt = (line_edit.text() if text is None else text).strip()
            color = QColor(txt) if txt else QColor(default_fallback)
            if txt and color.isValid():
                btn.setStyleSheet(
                    f"background-color: {color.name()}; border: 1px solid #666666; border-radius: 2px;"
                )
            elif not txt:
                btn.setStyleSheet(
                    "background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
                    "stop:0 #0072B2, stop:0.5 #FFFFFF, stop:1 #D55E00); "
                    "border: 1px solid #666666; border-radius: 2px;"
                )
            else:
                btn.setStyleSheet(
                    "background-color: #dddddd; border: 1px solid #999999; border-radius: 2px;"
                )

        def _pick_color():
            cur = line_edit.text().strip() or default_fallback or "white"
            initial = QColor(cur)
            if not initial.isValid():
                initial = QColor("white")
            chosen = QColorDialog.getColor(initial, self.tool_window.ui_area, "Select Color")
            if chosen.isValid():
                line_edit.setText(chosen.name())

        line_edit.textChanged.connect(_sync_swatch)
        btn.clicked.connect(_pick_color)
        _sync_swatch()
        return btn

    # ---------------- UI Construction -----------------
    def _build_ui(self, parent_widget):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)
        parent_widget.setLayout(main_layout)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, stretch=1)

        # Wrap Tab 1 in QScrollArea so narrow/short docked panels never clip
        self.tab_io = QWidget()
        self._build_io_tab(self.tab_io)
        self.tab_io_scroll = QScrollArea()
        self.tab_io_scroll.setWidgetResizable(True)
        self.tab_io_scroll.setFrameShape(_FRAME_NOFRAME)
        self.tab_io_scroll.setWidget(self.tab_io)
        self.tabs.addTab(self.tab_io_scroll, "Execution / IO")

        # Wrap Tab 2 in QScrollArea
        self.tab_viz = QWidget()
        self._build_viz_tab(self.tab_viz)
        self.tab_viz_scroll = QScrollArea()
        self.tab_viz_scroll.setWidgetResizable(True)
        self.tab_viz_scroll.setFrameShape(_FRAME_NOFRAME)
        self.tab_viz_scroll.setWidget(self.tab_viz)
        self.tabs.addTab(self.tab_viz_scroll, "Visualization")

        # Sync Top-M spinboxes between Tab 1 (Fast Doubles) and Tab 2 (Top-M Ranked Pairs)
        self.fast_top_m_spinbox.valueChanged.connect(self._sync_top_m_from_io)
        self.top_m_pairs_spinbox.valueChanged.connect(self._sync_top_m_from_viz)

        separator = QFrame()
        separator.setFrameShape(_FRAME_HLINE)
        separator.setFrameShadow(_FRAME_SUNKEN)
        main_layout.addWidget(separator)

        # Global Action Bar — split into two clean rows to fit ~520px width comfortably
        exec_row1 = QHBoxLayout()
        exec_row1.setSpacing(6)
        self.run_prediction_button = QPushButton("Run Prediction Script")
        self.run_prediction_button.setStyleSheet("font-weight: bold; padding: 4px 8px;")
        self.run_prediction_button.setToolTip(
            "Export target structure (if needed) and launch inference.py or two-stage fast_doubles.py."
        )
        self.run_prediction_button.clicked.connect(self._initiate_run_prediction_script)
        exec_row1.addWidget(self.run_prediction_button)

        self.stop_prediction_button = QPushButton("STOP")
        self.stop_prediction_button.setStyleSheet(
            "background-color: #c62828; color: white; font-weight: bold; padding: 4px 10px;"
        )
        self.stop_prediction_button.setToolTip("Terminate the running inference process.")
        self.stop_prediction_button.clicked.connect(lambda: self._stop_prediction_script(silent=False))
        self.stop_prediction_button.setVisible(False)
        exec_row1.addWidget(self.stop_prediction_button)

        self.load_button = QPushButton("Load CSV")
        self.load_button.setToolTip("Browse for an ESM-MSR output CSV and visualize it on the target model.")
        self.load_button.clicked.connect(self._handle_load_and_visualize)
        exec_row1.addWidget(self.load_button)

        self.load_last_output_button = QPushButton("Load Last Output")
        self.load_last_output_button.setToolTip(
            "Directly load the last completed prediction output CSV (or the configured Output CSV if it exists)."
        )
        self.load_last_output_button.setEnabled(False)
        self.load_last_output_button.clicked.connect(self._handle_load_last_output)
        exec_row1.addWidget(self.load_last_output_button)
        main_layout.addLayout(exec_row1)

        exec_row2 = QHBoxLayout()
        exec_row2.setSpacing(6)
        self.update_viz_button = QPushButton("Update Visualization")
        self.update_viz_button.setToolTip("Re-apply the current visualization settings to the loaded CSV.")
        self.update_viz_button.clicked.connect(self._update_visualization)
        self.update_viz_button.setEnabled(False)
        exec_row2.addWidget(self.update_viz_button)

        self.reset_viz_button = QPushButton("Reset / Clear Viz")
        self.reset_viz_button.setToolTip(
            "Close ESM-MSR generated mutant clones, remove ESM-MSR pseudobond groups & 2D legend labels, "
            "and restore the target model without touching other models or user pseudobonds."
        )
        self.reset_viz_button.clicked.connect(self._reset_visualization)
        exec_row2.addWidget(self.reset_viz_button)
        main_layout.addLayout(exec_row2)

        # Compact live progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumHeight(14)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Status: Ready")
        self.status_label.setWordWrap(True)
        main_layout.addWidget(self.status_label)

        self.prediction_output_label = QLabel("Predicted output file: None")
        self.prediction_output_label.setWordWrap(True)
        self.prediction_output_label.setStyleSheet("color: #555555; font-size: 11px;")
        main_layout.addWidget(self.prediction_output_label)

    def _build_io_tab(self, parent_widget):
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        parent_widget.setLayout(layout)

        # 1. Local Path Configuration
        paths_group = QGroupBox("Local Path Configuration")
        paths_grid = QGridLayout()
        paths_grid.setSpacing(5)
        paths_grid.setColumnStretch(1, 1)
        paths_group.setLayout(paths_grid)

        paths_grid.addWidget(QLabel("Base Repo Dir:"), 0, 0)
        self.base_repo_path_edit = QLineEdit(self.base_repo_path)
        self.base_repo_path_edit.setPlaceholderText("Path to esm-msr repository root")
        self.base_repo_path_edit.setToolTip("Root directory of the esm-msr repository (containing src/esm_msr/inference.py).")
        self.base_repo_path_edit.textChanged.connect(self._validate_file_paths)
        self.base_repo_path_edit.textChanged.connect(self._refresh_python_env_status)
        paths_grid.addWidget(self.base_repo_path_edit, 0, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(self._browse_base_repo)
        paths_grid.addWidget(btn, 0, 2)

        paths_grid.addWidget(QLabel("Python Env:"), 1, 0)
        env_row_box = QHBoxLayout()
        env_row_box.setContentsMargins(0, 0, 0, 0)
        env_row_box.setSpacing(3)
        self.python_env_edit = QLineEdit(self.python_env)
        self.python_env_edit.setPlaceholderText("Venv/conda dir, python binary, or env name")
        self.python_env_edit.setToolTip(
            "Accepts: (1) direct path to a python/python.exe executable, "
            "(2) path to a venv or conda environment folder, "
            "(3) a conda environment name (via 'conda run'), or blank for system python."
        )
        self.python_env_edit.textChanged.connect(self._refresh_python_env_status)
        env_row_box.addWidget(self.python_env_edit, stretch=1)

        self.setup_env_button = QPushButton("Setup...")
        self.setup_env_button.setStyleSheet("padding: 2px 5px;")
        self.setup_env_button.setToolTip(
            "Create an isolated msr_venv using ChimeraX's bundled Python 3.11 and install PyTorch + ESM-MSR automatically (no terminal needed)."
        )
        self.setup_env_button.clicked.connect(self._handle_open_env_setup_dialog)
        env_row_box.addWidget(self.setup_env_button)

        self.auto_detect_env_button = QPushButton("Auto-Detect")
        self.auto_detect_env_button.setStyleSheet("padding: 2px 5px;")
        self.auto_detect_env_button.setToolTip(
            "Scan local conda/mamba/venv environments on disk (~25 ms) and prioritize installs with esm_msr + torch."
        )
        self.auto_detect_env_button.clicked.connect(self._handle_auto_detect_python_env)
        env_row_box.addWidget(self.auto_detect_env_button)

        env_browse_btn = QPushButton("Browse...")
        env_browse_btn.setStyleSheet("padding: 2px 5px;")
        env_browse_btn.clicked.connect(self._browse_python_env)
        env_row_box.addWidget(env_browse_btn)
        paths_grid.addLayout(env_row_box, 1, 1, 1, 2)

        # Inline environment status / non-blocking first-run setup banner
        self.env_status_frame = QFrame()
        self.env_status_frame.setObjectName("esmMsrEnvBanner")
        env_status_layout = QHBoxLayout()
        env_status_layout.setContentsMargins(6, 4, 6, 4)
        env_status_layout.setSpacing(6)
        self.env_status_frame.setLayout(env_status_layout)

        self.env_status_label = QLabel("")
        self.env_status_label.setWordWrap(True)
        env_status_layout.addWidget(self.env_status_label, stretch=1)

        self.env_banner_setup_btn = QPushButton("One-Click Setup...")
        self.env_banner_setup_btn.setStyleSheet("font-weight: bold; padding: 3px 8px;")
        self.env_banner_setup_btn.setToolTip(
            "Create msr_venv and install PyTorch + ESM-MSR directly inside ChimeraX."
        )
        self.env_banner_setup_btn.clicked.connect(self._handle_open_env_setup_dialog)
        self.env_banner_setup_btn.setVisible(False)
        env_status_layout.addWidget(self.env_banner_setup_btn)
        paths_grid.addWidget(self.env_status_frame, 2, 0, 1, 3)

        # Compact discovered-environments picker row (shown after Auto-Detect)
        self.detected_env_label = QLabel("Detected:")
        self.detected_env_label.setVisible(False)
        paths_grid.addWidget(self.detected_env_label, 3, 0)
        self.detected_env_combo = QComboBox()
        self.detected_env_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.detected_env_combo.setMinimumContentsLength(10)
        self.detected_env_combo.setToolTip("Select a discovered local Python environment.")
        self.detected_env_combo.currentIndexChanged.connect(self._on_detected_env_selected)
        self.detected_env_combo.setVisible(False)
        paths_grid.addWidget(self.detected_env_combo, 3, 1, 1, 2)

        paths_grid.addWidget(QLabel("Output CSV:"), 4, 0)
        self.script_output_csv_path_edit = QLineEdit(self.script_output_csv_path)
        self.script_output_csv_path_edit.setPlaceholderText("Destination path for prediction CSV")
        self.script_output_csv_path_edit.setToolTip("Output CSV path for ESM-MSR predictions. Relative paths resolve against Base Repo Dir.")
        self.script_output_csv_path_edit.textChanged.connect(self._refresh_load_last_output_button)
        paths_grid.addWidget(self.script_output_csv_path_edit, 4, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(self._browse_script_output_csv)
        paths_grid.addWidget(btn, 4, 2)

        paths_grid.addWidget(QLabel("Base Weights:"), 5, 0)
        self.base_model_loc_edit = QLineEdit(self.base_model_loc)
        self.base_model_loc_edit.setPlaceholderText("Optional: local base model dir (blank = auto-download)")
        self.base_model_loc_edit.setToolTip(
            "Optional local directory for base model weights (ESM3/ESMC data/weights/*.pth root or ESMC-6B snapshot folder). "
            "Leave blank to automatically download/use the HuggingFace cache."
        )
        self.base_model_loc_edit.textChanged.connect(self._refresh_base_model_status)
        paths_grid.addWidget(self.base_model_loc_edit, 5, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(
            lambda: self._browse_generic_dir(self.base_model_loc_edit, "Select Base Model Directory", "base_model_loc")
        )
        paths_grid.addWidget(btn, 5, 2)

        layout.addWidget(paths_group)

        # 2. Compute Environment
        device_group = QGroupBox("Compute Environment")
        device_grid = QGridLayout()
        device_grid.setSpacing(6)
        device_group.setLayout(device_grid)

        device_grid.addWidget(QLabel("Device:"), 0, 0)
        self.device_combobox = QComboBox()
        self.device_combobox.addItems(["cuda", "cuda:0", "cuda:1", "mps", "cpu"])
        self.device_combobox.setToolTip("PyTorch device passed via --device.")
        self.device_combobox.currentTextChanged.connect(self._update_compute_warning)
        device_grid.addWidget(self.device_combobox, 0, 1)

        device_grid.addWidget(QLabel("Precision:"), 0, 2)
        self.model_dtype_combobox = QComboBox()
        self.model_dtype_combobox.addItems(["float32", "bfloat16", "float16"])
        self.model_dtype_combobox.setToolTip(
            "Inference precision passed via --model_dtype. "
            "float32 (default, CPU/GPU safe); bfloat16 (faster & lower VRAM on Ampere+ CUDA GPUs; strongly recommended for ESMC-6B); float16 (older GPUs)."
        )
        self.model_dtype_combobox.currentTextChanged.connect(self._refresh_base_model_status)
        self.model_dtype_combobox.currentTextChanged.connect(self._update_compute_warning)
        device_grid.addWidget(self.model_dtype_combobox, 0, 3)

        device_grid.addWidget(QLabel("Batch Size:"), 1, 0)
        self.batch_size_spinbox = QSpinBox()
        self.batch_size_spinbox.setRange(1, 512)
        self.batch_size_spinbox.setValue(1)
        self.batch_size_spinbox.setToolTip(
            "Inference batch size (--batch_size; default 1 for memory safety on CPU/laptops and zero slowdown on WT-view singles). "
            "Increase to 16–32 on CUDA GPUs for faster double-mutant or zero-shot screening; lower if you encounter out-of-memory errors."
        )
        device_grid.addWidget(self.batch_size_spinbox, 1, 1)

        self.keep_model_cached_checkbox = QCheckBox("Keep model cached")
        self.keep_model_cached_checkbox.setChecked(False)
        self.keep_model_cached_checkbox.setToolTip(
            "Optional (default OFF): keep a background inference worker alive between runs so repeated screens "
            "(e.g. evaluating one mutation at a time or iterating on fixed backbone mutations) skip reloading model weights from disk."
        )
        self.keep_model_cached_checkbox.toggled.connect(self._on_keep_model_cached_toggled)
        device_grid.addWidget(self.keep_model_cached_checkbox, 1, 2, 1, 2)

        device_grid.setColumnStretch(1, 1)
        device_grid.setColumnStretch(3, 1)

        self.cache_options_frame = QFrame()
        self.cache_options_frame.setFrameShape(_qt_enum(QFrame, "Shape", "StyledPanel"))
        self.cache_options_frame.setVisible(False)
        cache_opts_layout = QVBoxLayout()
        cache_opts_layout.setContentsMargins(6, 5, 6, 5)
        cache_opts_layout.setSpacing(4)
        self.cache_options_frame.setLayout(cache_opts_layout)

        cache_ctrl_row = QHBoxLayout()
        cache_ctrl_row.setSpacing(5)
        cache_ctrl_row.addWidget(QLabel("Idle:"))
        self.cache_idle_policy_combobox = QComboBox()
        self.cache_idle_policy_combobox.setSizeAdjustPolicy(_qt_enum(QComboBox, "SizeAdjustPolicy", "AdjustToContents"))
        self.cache_idle_policy_combobox.addItem("RAM offload (free VRAM)", "offload_ram")
        self.cache_idle_policy_combobox.addItem("Keep on device", "keep_device")
        self.cache_idle_policy_combobox.setToolTip(
            "GPU/MPS idle memory behavior between runs:\n"
            "• RAM offload (free VRAM) [default]: moves weights to host RAM after each run so GPU VRAM is freed immediately "
            "while reload takes ~1–2 s instead of full disk load.\n"
            "• Keep on device: keeps weights resident on GPU/MPS for instant back-to-back runs until Timeout or Unload."
        )
        self.cache_idle_policy_combobox.currentIndexChanged.connect(self._on_cache_policy_changed)
        cache_ctrl_row.addWidget(self.cache_idle_policy_combobox, stretch=1)

        cache_ctrl_row.addWidget(QLabel("Timeout:"))
        self.cache_timeout_spinbox = QSpinBox()
        self.cache_timeout_spinbox.setRange(0, 120)
        self.cache_timeout_spinbox.setValue(10)
        self.cache_timeout_spinbox.setSuffix(" min")
        self.cache_timeout_spinbox.setSpecialValueText("Never")
        self.cache_timeout_spinbox.setMaximumWidth(98)
        self.cache_timeout_spinbox.setToolTip(
            "Automatically unload cached weights and stop the background worker after this many idle minutes (0 = Never)."
        )
        self.cache_timeout_spinbox.valueChanged.connect(self._on_cache_timeout_changed)
        cache_ctrl_row.addWidget(self.cache_timeout_spinbox)

        self.unload_model_button = QPushButton("Unload")
        self.unload_model_button.setEnabled(False)
        self.unload_model_button.setStyleSheet("padding: 2px 8px;")
        self.unload_model_button.setToolTip("Immediately unload cached model weights and free worker RAM/VRAM.")
        self.unload_model_button.clicked.connect(self._handle_unload_cached_model)
        cache_ctrl_row.addWidget(self.unload_model_button)
        cache_opts_layout.addLayout(cache_ctrl_row)

        self.cache_status_label = QLabel("")
        self.cache_status_label.setWordWrap(True)
        self.cache_status_label.setSizePolicy(_SIZE_EXPANDING, _qt_enum(QSizePolicy, "Policy", "Minimum"))
        self.cache_status_label.setStyleSheet("color: #555555; font-size: 11px;")
        cache_opts_layout.addWidget(self.cache_status_label)

        device_grid.addWidget(self.cache_options_frame, 2, 0, 1, 4)

        self.compute_warning_label = QLabel("")
        self.compute_warning_label.setWordWrap(True)
        self.compute_warning_label.setStyleSheet(
            "color: #9a6700; background-color: #fff8e1; border: 1px solid #f0c36d; "
            "border-radius: 3px; padding: 3px 6px; font-size: 11px;"
        )
        self.compute_warning_label.setVisible(False)
        device_grid.addWidget(self.compute_warning_label, 3, 0, 1, 4)

        layout.addWidget(device_group)

        # 3. Model Configuration Files
        files_group = QGroupBox("Model Configuration Files")
        files_grid = QGridLayout()
        files_grid.setSpacing(5)
        files_grid.setColumnStretch(1, 1)
        files_group.setLayout(files_grid)

        files_grid.addWidget(QLabel("Base Model:"), 0, 0)
        self.backbone_combobox = QComboBox()
        self.backbone_combobox.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.backbone_combobox.setMinimumContentsLength(14)
        self.backbone_combobox.addItem("Auto (from checkpoint)", "")
        for _bb_key in ("esm3_sm_open_v0", "esmc_600m", "esmc_6b"):
            self.backbone_combobox.addItem(BASE_MODEL_SPECS[_bb_key]["label"], _bb_key)
        self.backbone_combobox.setToolTip(
            "Base pretrained model (--backbone): 'Auto' reads the checkpoint's hparams.yaml (defaulting to ESM3-small-open); "
            "or explicitly choose ESM3-small-open (structure+seq), ESMC-600M (seq-only), or ESMC-6B (seq-only)."
        )
        self.backbone_combobox.currentIndexChanged.connect(self._on_backbone_changed)
        files_grid.addWidget(self.backbone_combobox, 0, 1)

        self.download_base_model_button = QPushButton("Download")
        self.download_base_model_button.setToolTip(
            "Pre-download the selected base model weights from HuggingFace into the local cache "
            "(base models also download automatically on first run)."
        )
        self.download_base_model_button.clicked.connect(self._handle_download_base_model)
        files_grid.addWidget(self.download_base_model_button, 0, 2)

        self.base_model_status_label = QLabel("")
        self.base_model_status_label.setWordWrap(True)
        self.base_model_status_label.setStyleSheet("color: #555555; font-size: 11px;")
        files_grid.addWidget(self.base_model_status_label, 1, 0, 1, 3)

        files_grid.addWidget(QLabel("Checkpoint:"), 2, 0)
        self.checkpoint_path_edit = QLineEdit(self.checkpoint_path)
        self.checkpoint_path_edit.setPlaceholderText(".ckpt, .safetensors, or hf://... (disabled in Zero-shot mode)")
        self.checkpoint_path_edit.setToolTip(
            "Path to LoRA checkpoint (.safetensors or .ckpt). Click 'HF LoRAs...' to download from HuggingFace, "
            "or check 'Zero-shot' below to run the pretrained base model without adapters."
        )
        self.checkpoint_path_edit.textChanged.connect(self._validate_file_paths)
        self.checkpoint_path_edit.textChanged.connect(self._sync_default_lora_alphas)
        self.checkpoint_path_edit.textChanged.connect(self._refresh_base_model_status)
        self.checkpoint_path_edit.textChanged.connect(self._update_model_option_states)
        self.checkpoint_path_edit.textEdited.connect(self._on_checkpoint_text_edited)
        files_grid.addWidget(self.checkpoint_path_edit, 2, 1)

        ckpt_btn_box = QHBoxLayout()
        ckpt_btn_box.setContentsMargins(0, 0, 0, 0)
        ckpt_btn_box.setSpacing(3)
        self.download_hf_lora_button = QPushButton("HF LoRAs...")
        self.download_hf_lora_button.setStyleSheet("padding: 2px 6px;")
        self.download_hf_lora_button.setToolTip(
            f"Browse and download LoRA checkpoints from HuggingFace (default: {DEFAULT_HF_LORA_REPO}) into LoRA_models/."
        )
        self.download_hf_lora_button.clicked.connect(self._handle_open_hf_lora_dialog)
        ckpt_btn_box.addWidget(self.download_hf_lora_button)

        self.checkpoint_browse_btn = QPushButton("Browse...")
        self.checkpoint_browse_btn.setStyleSheet("padding: 2px 6px;")
        self.checkpoint_browse_btn.clicked.connect(self._browse_checkpoint_path)
        ckpt_btn_box.addWidget(self.checkpoint_browse_btn)
        files_grid.addLayout(ckpt_btn_box, 2, 2)

        files_grid.addWidget(QLabel("LoRA Config:"), 3, 0)
        self.config_file_edit = QLineEdit(self.config_file)
        self.config_file_edit.setPlaceholderText("Optional JSON/YAML (auto-detects hparams.yaml)")
        self.config_file_edit.setToolTip(
            "Optional LoRA config JSON (--lora_config) or Lightning hparams.yaml (--hparams_path). "
            "Leave blank to auto-detect hparams.yaml beside the checkpoint."
        )
        self.config_file_edit.textChanged.connect(self._validate_file_paths)
        self.config_file_edit.textChanged.connect(self._sync_default_lora_alphas)
        self.config_file_edit.textChanged.connect(self._refresh_base_model_status)
        self.config_file_edit.textChanged.connect(self._update_model_option_states)
        files_grid.addWidget(self.config_file_edit, 3, 1)
        self.config_browse_btn = QPushButton("Browse...")
        self.config_browse_btn.clicked.connect(
            lambda: self._browse_generic(
                self.config_file_edit,
                "Select Config",
                "JSON/YAML (*.json *.yaml *.yml);;All (*)",
                "config_file",
            )
        )
        files_grid.addWidget(self.config_browse_btn, 3, 2)

        self.file_warning_label = QLabel("")
        self.file_warning_label.setWordWrap(True)
        self.file_warning_label.setStyleSheet("color: #c62828; font-weight: bold;")
        self.file_warning_label.setVisible(False)
        files_grid.addWidget(self.file_warning_label, 4, 0, 1, 3)

        layout.addWidget(files_group)

        # 4. Screening Config
        screening_config_group = QGroupBox("Screening Config")
        screening_config_layout = QVBoxLayout()
        screening_config_layout.setSpacing(6)
        screening_config_group.setLayout(screening_config_layout)

        # Target Selection
        target_group = QGroupBox("Target Selection")
        target_outer = QVBoxLayout()
        target_outer.setSpacing(5)
        target_group.setLayout(target_outer)

        target_row1 = QHBoxLayout()
        target_row1.setSpacing(5)

        target_row1.addWidget(QLabel("Target Model:"))
        self.pred_model_combobox = QComboBox()
        self.pred_model_combobox.setSizePolicy(_SIZE_EXPANDING, _SIZE_FIXED)
        self.pred_model_combobox.currentIndexChanged.connect(self._on_model_selected)
        target_row1.addWidget(self.pred_model_combobox, stretch=1)

        self.pred_refresh_models_button = QPushButton("Refresh")
        self.pred_refresh_models_button.setToolTip("Refresh the list of open ChimeraX atomic models and chains.")
        self.pred_refresh_models_button.clicked.connect(lambda: self._refresh_models())
        target_row1.addWidget(self.pred_refresh_models_button)

        target_row1.addWidget(QLabel("Chain:"))
        self.pred_chain_id_combobox = QComboBox()
        self.pred_chain_id_combobox.setEditable(True)
        self.pred_chain_id_combobox.setMaximumWidth(75)
        self.pred_chain_id_combobox.currentTextChanged.connect(self._on_pred_chain_changed)
        target_row1.addWidget(self.pred_chain_id_combobox)
        target_outer.addLayout(target_row1)

        target_row2 = QHBoxLayout()
        target_row2.setSpacing(5)
        target_row2.addWidget(QLabel("Backbone Muts:"))
        self.backbone_muts_edit = QLineEdit()
        self.backbone_muts_edit.setPlaceholderText("e.g. A12C:D15E (optional fixed muts)")
        self.backbone_muts_edit.setToolTip(
            "Optional PDB-numbered mutations to fix on the target (colon- or comma-separated, e.g. A12C:D15E or G-2A,A15AC). "
            "Fixed positions are locked from being re-mutated so you can see how additional mutations interact with them."
        )
        self.backbone_muts_edit.textChanged.connect(self._update_backbone_muts_status)
        target_row2.addWidget(self.backbone_muts_edit, stretch=1)

        target_row2.addWidget(QLabel("Ref:"))
        self.backbone_ref_combobox = QComboBox()
        self.backbone_ref_combobox.setSizeAdjustPolicy(_qt_enum(QComboBox, "SizeAdjustPolicy", "AdjustToContents"))
        self.backbone_ref_combobox.addItem("Mutated bg (ΔΔG|B)", "background")
        self.backbone_ref_combobox.addItem("Original WT (B+M)", "wt")
        self.backbone_ref_combobox.setToolTip(
            "Reference state when Backbone Muts (B) are specified:\n"
            "• Mutated bg (ΔΔG|B) [default]: mutates the reference sequence S0 → S0+B on the WT backbone "
            "(--backbone_mutation); scores conditional ΔΔG(M | B) and captures interactions even in fast 1-pass WT-view singles.\n"
            "• Original WT (B+M): keeps original WT S0 and evaluates compound variants B:M for total ΔΔG(B+M) "
            "and direct epistasis between B and additional single mutations (automatically uses Dual-view WT+MT in Auto mode)."
        )
        self.backbone_ref_combobox.currentIndexChanged.connect(self._update_backbone_muts_status)
        target_row2.addWidget(self.backbone_ref_combobox)
        target_outer.addLayout(target_row2)

        self.backbone_muts_status_label = QLabel("")
        self.backbone_muts_status_label.setWordWrap(True)
        self.backbone_muts_status_label.setSizePolicy(_SIZE_EXPANDING, _qt_enum(QSizePolicy, "Policy", "Minimum"))
        self.backbone_muts_status_label.setVisible(False)
        target_outer.addWidget(self.backbone_muts_status_label)

        screening_config_layout.addWidget(target_group)

        # Mutation Scope
        scope_group = QGroupBox("Mutation Scope (Mutually Exclusive)")
        scope_layout = QVBoxLayout()
        scope_layout.setSpacing(5)
        scope_group.setLayout(scope_layout)

        self.scope_btn_group = QButtonGroup()

        # Mode 1: Full Screen
        meth1_row1 = QHBoxLayout()
        self.radio_full = QRadioButton("1. Full Screen:")
        self.scope_btn_group.addButton(self.radio_full)
        meth1_row1.addWidget(self.radio_full)

        self.mode_combobox = QComboBox()
        self.mode_combobox.addItems(["singles", "singles+doubles"])
        self.mode_combobox.setToolTip(
            "'singles' runs fast single-pass WT-view site-saturation mutagenesis by default "
            "(override to dual-view in Advanced Model Options); 'singles+doubles' runs dual-view WT+MT screening for epistasis."
        )
        self.mode_combobox.currentTextChanged.connect(self._update_scope_ui)
        meth1_row1.addWidget(self.mode_combobox)

        self.screen_except_checkbox = QCheckBox("Invert (Except)")
        self.screen_except_checkbox.setToolTip("If checked, passes --screen_residues_except instead of --screen_residues.")
        meth1_row1.addWidget(self.screen_except_checkbox)
        meth1_row1.addStretch()
        scope_layout.addLayout(meth1_row1)

        meth1_row2 = QHBoxLayout()
        meth1_row2.addSpacing(20)
        meth1_row2.addWidget(QLabel("Positions:"))
        self.selected_residues_edit = QLineEdit()
        self.selected_residues_edit.setPlaceholderText("e.g. 11,12,15A (blank = all)")
        self.selected_residues_edit.setToolTip(
            "Comma-separated PDB residue positions (supports negative indices & insertion codes like -2,15A). "
            "Applies to Mode 1 and Mode 3 Stage-1 scan. Leave empty to screen all residues."
        )
        meth1_row2.addWidget(self.selected_residues_edit, stretch=1)

        self.grab_sel_button = QPushButton("Grab Selection")
        self.grab_sel_button.setToolTip(
            "Populate Positions from currently selected atoms in the selected Target Model and Chain (preserving insertion codes)."
        )
        self.grab_sel_button.clicked.connect(self._grab_selection)
        meth1_row2.addWidget(self.grab_sel_button)
        scope_layout.addLayout(meth1_row2)

        meth1_row3 = QHBoxLayout()
        meth1_row3.addSpacing(20)
        self.enable_distance_checkbox = QCheckBox("Filter doubles by WT heavy-atom distance (Å):")
        self.enable_distance_checkbox.setChecked(False)
        self.enable_distance_checkbox.setToolTip(
            "Restrict double-mutant pairs to residues within the specified WT heavy-atom distance (--distance_threshold + --calculate_distances)."
        )
        self.enable_distance_checkbox.toggled.connect(self._toggle_distance_spinbox)
        meth1_row3.addWidget(self.enable_distance_checkbox)

        self.distance_threshold_spinbox = QDoubleSpinBox()
        self.distance_threshold_spinbox.setRange(0.0, 100.0)
        self.distance_threshold_spinbox.setValue(6.0)
        self.distance_threshold_spinbox.setEnabled(False)
        self.distance_threshold_spinbox.setToolTip("Maximum WT heavy-atom distance in Angstroms for double-mutant pairing.")
        meth1_row3.addWidget(self.distance_threshold_spinbox)
        meth1_row3.addStretch()
        scope_layout.addLayout(meth1_row3)

        # Mode 2: Direct Mutations
        meth2_layout = QHBoxLayout()
        self.radio_explicit = QRadioButton("2. Direct Mutations:")
        self.scope_btn_group.addButton(self.radio_explicit)
        meth2_layout.addWidget(self.radio_explicit)

        self.mutations_edit = QLineEdit()
        self.mutations_edit.setPlaceholderText("e.g. A12C,A12C:D15E")
        self.mutations_edit.setToolTip("Comma-separated PDB-numbered mutations passed via --mutations (e.g. A12C,A12C:D15E).")
        self.mutations_edit.textChanged.connect(self._update_backbone_muts_status)
        meth2_layout.addWidget(self.mutations_edit, stretch=1)
        scope_layout.addLayout(meth2_layout)

        # Mode 3: Fast Top-N Multis (2-Stage, order 2..10, defaults to doubles)
        self.radio_fast_doubles = QRadioButton("3. Fast Top-N Multis (2-Stage):")
        self.radio_fast_doubles.setToolTip(
            "Stage 1: fast cached WT-pass singles scan. Selection: exact top-N additive multi-mutants "
            "of the chosen order (2=doubles through 10-mutants). Stage 2: dual-view (WT+MT) rescoring and re-ranking into a unified CSV."
        )
        self.scope_btn_group.addButton(self.radio_fast_doubles)
        scope_layout.addWidget(self.radio_fast_doubles)

        meth4_row1 = QHBoxLayout()
        meth4_row1.addSpacing(20)
        meth4_row1.addWidget(QLabel("Order:"))
        self.fast_order_combobox = QComboBox()
        self.fast_order_combobox.addItem("2 (Doubles)", 2)
        self.fast_order_combobox.addItem("3 (Triples)", 3)
        self.fast_order_combobox.addItem("4 (Quads)", 4)
        for _ord in range(5, 11):
            self.fast_order_combobox.addItem(f"{_ord}-mutants", _ord)
        self.fast_order_combobox.setCurrentIndex(0)  # Default: 2 (Doubles)
        self.fast_order_combobox.setToolTip(
            "Number of simultaneous mutations per multi-mutant (2=doubles through 10-mutants; defaults to 2)."
        )
        meth4_row1.addWidget(self.fast_order_combobox)

        meth4_row1.addSpacing(6)
        meth4_row1.addWidget(QLabel("Top N:"))
        self.fast_top_n_spinbox = QSpinBox()
        self.fast_top_n_spinbox.setRange(1, 1_000_000)
        self.fast_top_n_spinbox.setSingleStep(100)
        self.fast_top_n_spinbox.setValue(1000)
        self.fast_top_n_spinbox.setMaximumWidth(112)
        self.fast_top_n_spinbox.setToolTip(
            "Number of top additive multi-mutants passed to Stage-2 dual-view rescoring (1 to 1,000,000)."
        )
        meth4_row1.addWidget(self.fast_top_n_spinbox)

        meth4_row1.addSpacing(6)
        meth4_row1.addWidget(QLabel("Top M:"))
        self.fast_top_m_spinbox = QSpinBox()
        self.fast_top_m_spinbox.setRange(1, 12)
        self.fast_top_m_spinbox.setValue(5)
        self.fast_top_m_spinbox.setMaximumWidth(76)
        self.fast_top_m_spinbox.setToolTip(
            "Synced with Tab 2's Top-M Ranked Pairs control; immediately visualized upon 'Load Last Output'."
        )
        meth4_row1.addWidget(self.fast_top_m_spinbox)
        meth4_row1.addStretch()
        scope_layout.addLayout(meth4_row1)

        meth4_row2 = QHBoxLayout()
        meth4_row2.addSpacing(20)
        self.fast_filter_cys_pro_checkbox = QCheckBox("Filter Cys/Pro before Stage 2")
        self.fast_filter_cys_pro_checkbox.setChecked(False)
        self.fast_filter_cys_pro_checkbox.setToolTip(
            "Exclude WT/Mut Cys and Pro residues before Stage-2 multi-mutant selection "
            "(individual Tab 2 No WT/Mut Cys/Pro checkboxes are also respected)."
        )
        meth4_row2.addWidget(self.fast_filter_cys_pro_checkbox)

        self.fast_enable_dist_checkbox = QCheckBox("Dist <=")
        self.fast_enable_dist_checkbox.setChecked(False)
        self.fast_enable_dist_checkbox.setToolTip(
            "Optional heavy-atom distance filter requiring all pairs of mutated residues in each multi-mutant "
            "to lie within the threshold (off by default so distant stabilizing combinations are discovered)."
        )
        self.fast_enable_dist_checkbox.toggled.connect(self._toggle_fast_dist_spinbox)
        meth4_row2.addWidget(self.fast_enable_dist_checkbox)

        self.fast_dist_spinbox = QDoubleSpinBox()
        self.fast_dist_spinbox.setRange(0.0, 100.0)
        self.fast_dist_spinbox.setValue(10.0)
        self.fast_dist_spinbox.setSuffix(" Å")
        self.fast_dist_spinbox.setMaximumWidth(98)
        self.fast_dist_spinbox.setEnabled(False)
        self.fast_dist_spinbox.setToolTip("Max pairwise WT heavy-atom distance (Å) among mutated residues for Stage-2 multi-mutant selection.")
        meth4_row2.addWidget(self.fast_dist_spinbox)
        meth4_row2.addStretch()
        scope_layout.addLayout(meth4_row2)

        # Mode 4: Combinatorial Screen (required positions; Deterministic exhaustive or Heuristic MCMC)
        self.radio_combinatorial = QRadioButton("4. Combinatorial Screen:")
        self.radio_combinatorial.setToolTip(
            "Screen combinations of mutations across a required set of PDB residue positions using either "
            "Deterministic (exhaustive up to Max Muts) or Heuristic (batched parallel Metropolis-Hastings MCMC)."
        )
        self.scope_btn_group.addButton(self.radio_combinatorial)
        scope_layout.addWidget(self.radio_combinatorial)

        meth5_row1 = QHBoxLayout()
        meth5_row1.addSpacing(20)
        meth5_row1.addWidget(QLabel("Positions:"))
        self.comb_positions_edit = QLineEdit()
        self.comb_positions_edit.setPlaceholderText("e.g. 12,15,28 (required)")
        self.comb_positions_edit.setToolTip(
            "Required comma-separated PDB residue positions (at least 2; supports negative indices and insertion codes "
            "like -2,15A). More than 4 positions triggers an exponential-cost warning."
        )
        self.comb_positions_edit.textChanged.connect(self._update_combinatorial_status)
        self.comb_positions_edit.textChanged.connect(self._update_backbone_muts_status)
        meth5_row1.addWidget(self.comb_positions_edit, stretch=1)

        self.comb_grab_sel_button = QPushButton("Grab Selection")
        self.comb_grab_sel_button.setToolTip(
            "Populate Combinatorial Positions from currently selected atoms in the selected Target Model and Chain."
        )
        self.comb_grab_sel_button.clicked.connect(self._grab_comb_selection)
        meth5_row1.addWidget(self.comb_grab_sel_button)
        scope_layout.addLayout(meth5_row1)

        meth5_row2 = QHBoxLayout()
        meth5_row2.addSpacing(20)
        meth5_row2.addWidget(QLabel("Strategy:"))
        self.comb_strategy_combobox = QComboBox()
        self.comb_strategy_combobox.addItem("Deterministic (Exhaustive)", "deterministic")
        self.comb_strategy_combobox.addItem("Heuristic (MCMC)", "mcmc")
        self.comb_strategy_combobox.setCurrentIndex(0)
        self.comb_strategy_combobox.setToolTip(
            "Deterministic evaluates all non-WT combinations up to Max Muts; "
            "Heuristic (MCMC) runs batched parallel Metropolis-Hastings sampling with adjustable temperature T."
        )
        self.comb_strategy_combobox.currentIndexChanged.connect(self._update_scope_ui)
        meth5_row2.addWidget(self.comb_strategy_combobox)

        meth5_row2.addSpacing(6)
        meth5_row2.addWidget(QLabel("Max Muts:"))
        self.comb_max_muts_spinbox = QSpinBox()
        self.comb_max_muts_spinbox.setRange(0, 50)
        self.comb_max_muts_spinbox.setSpecialValueText("All (k)")
        self.comb_max_muts_spinbox.setValue(0)
        self.comb_max_muts_spinbox.setMaximumWidth(98)
        self.comb_max_muts_spinbox.setToolTip(
            "Maximum simultaneous mutations per variant (Hamming order 1..m_max). "
            "Leave at 'All (k)' to allow all selected positions to mutate simultaneously (all 20^k - 1 combinations)."
        )
        self.comb_max_muts_spinbox.valueChanged.connect(self._update_combinatorial_status)
        meth5_row2.addWidget(self.comb_max_muts_spinbox)
        meth5_row2.addStretch()
        scope_layout.addLayout(meth5_row2)

        self.comb_mcmc_widget = QWidget()
        meth5_mcmc_layout = QHBoxLayout(self.comb_mcmc_widget)
        meth5_mcmc_layout.setContentsMargins(20, 0, 0, 0)
        meth5_mcmc_layout.setSpacing(6)
        meth5_mcmc_layout.addWidget(QLabel("Temp (T):"))
        self.comb_temp_spinbox = QDoubleSpinBox()
        self.comb_temp_spinbox.setRange(0.0, 100.0)
        self.comb_temp_spinbox.setSingleStep(0.1)
        self.comb_temp_spinbox.setDecimals(2)
        self.comb_temp_spinbox.setValue(0.50)
        self.comb_temp_spinbox.setMaximumWidth(90)
        self.comb_temp_spinbox.setToolTip(
            "Metropolis-Hastings temperature T in kcal/mol (higher T explores more broadly; 0.00 = strict greedy hill climbing)."
        )
        self.comb_temp_spinbox.valueChanged.connect(self._update_combinatorial_status)
        meth5_mcmc_layout.addWidget(self.comb_temp_spinbox)

        meth5_mcmc_layout.addWidget(QLabel("Steps:"))
        self.comb_steps_spinbox = QSpinBox()
        self.comb_steps_spinbox.setRange(1, 100_000)
        self.comb_steps_spinbox.setSingleStep(50)
        self.comb_steps_spinbox.setValue(200)
        self.comb_steps_spinbox.setMaximumWidth(94)
        self.comb_steps_spinbox.setToolTip("Number of MCMC proposal steps per chain.")
        self.comb_steps_spinbox.valueChanged.connect(self._update_combinatorial_status)
        meth5_mcmc_layout.addWidget(self.comb_steps_spinbox)

        meth5_mcmc_layout.addWidget(QLabel("Chains:"))
        self.comb_chains_spinbox = QSpinBox()
        self.comb_chains_spinbox.setRange(1, 128)
        self.comb_chains_spinbox.setValue(8)
        self.comb_chains_spinbox.setMaximumWidth(78)
        self.comb_chains_spinbox.setToolTip(
            "Number of parallel MCMC chains evaluated together in batched forward passes with score caching."
        )
        self.comb_chains_spinbox.valueChanged.connect(self._update_combinatorial_status)
        meth5_mcmc_layout.addWidget(self.comb_chains_spinbox)
        meth5_mcmc_layout.addStretch()
        self.comb_mcmc_widget.setVisible(False)
        scope_layout.addWidget(self.comb_mcmc_widget)

        meth5_row4 = QHBoxLayout()
        meth5_row4.addSpacing(20)
        self.comb_exclude_mut_cp_checkbox = QCheckBox("Exclude Mut Cys/Pro")
        self.comb_exclude_mut_cp_checkbox.setChecked(False)
        self.comb_exclude_mut_cp_checkbox.setToolTip(
            "Exclude mutations TO Cysteine or Proline while keeping all explicitly selected wild-type positions."
        )
        self.comb_exclude_mut_cp_checkbox.toggled.connect(self._update_combinatorial_status)
        meth5_row4.addWidget(self.comb_exclude_mut_cp_checkbox)

        meth5_row4.addSpacing(8)
        self.comb_seed_label = QLabel("Seed:")
        meth5_row4.addWidget(self.comb_seed_label)
        self.comb_seed_spinbox = QSpinBox()
        self.comb_seed_spinbox.setRange(0, 999_999)
        self.comb_seed_spinbox.setValue(42)
        self.comb_seed_spinbox.setMaximumWidth(94)
        self.comb_seed_spinbox.setToolTip("Random seed for reproducible MCMC trajectories.")
        meth5_row4.addWidget(self.comb_seed_spinbox)
        meth5_row4.addStretch()
        scope_layout.addLayout(meth5_row4)

        self.comb_warning_label = QLabel("")
        self.comb_warning_label.setWordWrap(True)
        self.comb_warning_label.setVisible(False)
        scope_layout.addWidget(self.comb_warning_label)

        screening_config_layout.addWidget(scope_group)

        self.radio_full.toggled.connect(self._update_scope_ui)
        self.radio_explicit.toggled.connect(self._update_scope_ui)
        self.radio_fast_doubles.toggled.connect(self._update_scope_ui)
        self.radio_combinatorial.toggled.connect(self._update_scope_ui)
        self.radio_full.setChecked(True)

        # Screening Parameters
        runtime_group = QGroupBox("Screening Parameters")
        runtime_layout = QVBoxLayout()
        runtime_layout.setSpacing(5)
        runtime_group.setLayout(runtime_layout)

        # Canonical Zero-Shot preset toggle (works for ESM3-small-open, ESMC-600M, and ESMC-6B)
        self.zero_shot_checkbox = QCheckBox("Zero-shot (pretrained base model)")
        self.zero_shot_checkbox.setChecked(False)
        self.zero_shot_checkbox.setToolTip(
            "Standard zero-shot preset (--zero_shot) for the selected Base Model (ESM3-small-open, ESMC-600M, or ESMC-6B): "
            "omits LoRA checkpoints and locks Sigma = 0.0, Mask Strategy = independent, pLDDT Mode = one (for ESM3), "
            "and calibration heads disabled. Uncheck to restore defaults or customize advanced settings manually."
        )
        self.zero_shot_checkbox.toggled.connect(self._on_zero_shot_toggled)
        runtime_layout.addWidget(self.zero_shot_checkbox)

        param_row = QHBoxLayout()
        param_row.addWidget(QLabel("Mask Strategy:"))
        self.mask_strategy_combobox = QComboBox()
        self.mask_strategy_combobox.addItem("Checkpoint default", "")
        self.mask_strategy_combobox.addItem("none (unmasked)", "none")
        self.mask_strategy_combobox.addItem("marginal", "marginal")
        self.mask_strategy_combobox.addItem("independent", "independent")
        self.mask_strategy_combobox.setToolTip(
            "'Checkpoint default' omits --mask_strategy so inference uses the checkpoint's hparams.yaml setting; "
            "'none (unmasked)', 'marginal', and 'independent' override both WT and MT passes."
        )
        self.mask_strategy_combobox.currentIndexChanged.connect(self._update_sigma_zero_warning)
        param_row.addWidget(self.mask_strategy_combobox)

        param_row.addSpacing(8)
        param_row.addWidget(QLabel("Sigma (σ):"))
        self.sigma_spinbox = QDoubleSpinBox()
        self.sigma_spinbox.setRange(0.0, 100.0)
        self.sigma_spinbox.setSingleStep(0.1)
        self.sigma_spinbox.setValue(1.0)
        self.sigma_spinbox.setToolTip(
            "Tied LoRA alpha scaling factor sigma (σ) preserving the checkpoint's WT:MT alpha ratio. "
            "1.0 = standard fine-tuned model; 0.0 = zeroes both LoRA adapters (use 'Zero-shot (pretrained base model)' above for standard zero-shot)."
        )
        self.sigma_spinbox.valueChanged.connect(self._update_sigma_zero_warning)
        param_row.addWidget(self.sigma_spinbox)
        param_row.addStretch()
        runtime_layout.addLayout(param_row)

        self.sigma_zero_warning_label = QLabel("")
        self.sigma_zero_warning_label.setWordWrap(True)
        self.sigma_zero_warning_label.setStyleSheet(
            "color: #9a6700; background-color: #fff8e1; border: 1px solid #f0c36d; "
            "border-radius: 3px; padding: 4px 6px; font-size: 11px;"
        )
        self.sigma_zero_warning_label.setVisible(False)
        runtime_layout.addWidget(self.sigma_zero_warning_label)

        self.fix_noncanonical_checkbox = QCheckBox("Replace non-canonical residues")
        self.fix_noncanonical_checkbox.setChecked(True)
        self.fix_noncanonical_checkbox.setToolTip(
            "Replace non-canonical residues (e.g. MSE -> MET) via PDBFixer before inference. Uncheck to pass --skip_fix_noncanonical."
        )
        runtime_layout.addWidget(self.fix_noncanonical_checkbox)

        # Collapsible Advanced Model Options
        self.toggle_advanced_button = QPushButton("▸ Advanced Model Options")
        self.toggle_advanced_button.setCheckable(True)
        self.toggle_advanced_button.setChecked(False)
        self.toggle_advanced_button.setStyleSheet("text-align: left; padding: 3px 8px;")
        self.toggle_advanced_button.setToolTip(
            "Configure WT-view vs. Dual-view override, pLDDT conditioning, calibration heads, per-head WT/MT masking, "
            "per-head LoRA α, and optional manual WT/MT calibration scale & bias overrides."
        )
        self.toggle_advanced_button.toggled.connect(self._toggle_advanced_options)
        runtime_layout.addWidget(self.toggle_advanced_button)

        self.advanced_options_frame = QFrame()
        self.advanced_options_frame.setFrameShape(_qt_enum(QFrame, "Shape", "StyledPanel"))
        self.advanced_options_frame.setVisible(False)
        adv_layout = QVBoxLayout()
        adv_layout.setContentsMargins(6, 6, 6, 6)
        adv_layout.setSpacing(6)
        self.advanced_options_frame.setLayout(adv_layout)

        # Row 0: Inference View override (WT-view default for singles; Dual-view default for doubles/epistasis)
        adv_view_row = QHBoxLayout()
        adv_view_row.setSpacing(6)
        adv_view_row.addWidget(QLabel("Inference View:"))
        self.inference_view_combobox = QComboBox()
        self.inference_view_combobox.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.inference_view_combobox.addItem("Auto (WT-view singles / Dual-view doubles)", "")
        self.inference_view_combobox.addItem("Force WT-view only (--skip_reverse)", "wt_only")
        self.inference_view_combobox.addItem("Force Dual-view (WT + MT, slower on singles)", "dual_view")
        self.inference_view_combobox.setToolTip(
            "Controls whether the MT-context pass runs (--skip_reverse). "
            "'Auto' (default) uses fast single-pass WT-view for Full Screen singles and Dual-view (WT+MT) for doubles, Direct Mutations, Combinatorial Screen, and Original-WT compound backbone screens. "
            "Choose 'Force Dual-view' to run the MT pass on singles too, or 'Force WT-view only' for fast additive approximations."
        )
        self.inference_view_combobox.currentIndexChanged.connect(self._update_backbone_muts_status)
        adv_view_row.addWidget(self.inference_view_combobox, stretch=1)
        adv_layout.addLayout(adv_view_row)

        # Row A: pLDDT Mode + Enable calibration heads
        adv_top_row = QHBoxLayout()
        adv_top_row.setSpacing(6)
        adv_top_row.addWidget(QLabel("pLDDT Mode:"))
        self.plddt_mode_combobox = QComboBox()
        self.plddt_mode_combobox.addItem("Checkpoint default", "")
        self.plddt_mode_combobox.addItem("zero (zeros)", "zero")
        self.plddt_mode_combobox.addItem("one (1.0 on finite coords)", "one")
        self.plddt_mode_combobox.addItem("infer (from PDB)", "infer")
        self.plddt_mode_combobox.setToolTip(
            "pLDDT conditioning passed via --plddt_mode: 'Checkpoint default' uses hparams.yaml ('zero' for released ESM-MSR); "
            "'one' matches standard ESM3 zero-shot; 'infer' normalizes AF2/ESMFold pLDDTs and falls back to 1.0 on crystal structures."
        )
        self.plddt_mode_combobox.currentIndexChanged.connect(self._update_sigma_zero_warning)
        adv_top_row.addWidget(self.plddt_mode_combobox)
        adv_top_row.addStretch()
        adv_layout.addLayout(adv_top_row)

        self.enable_calibration_checkbox = QCheckBox("Enable calibration heads (uncheck for --disable_calibration)")
        self.enable_calibration_checkbox.setChecked(True)
        self.enable_calibration_checkbox.setToolTip(
            "When checked (default), applies affine WT/MT calibration heads (scale · LLR + bias). "
            "Uncheck to pass --disable_calibration and output raw log-odds (locked OFF in Zero-shot mode)."
        )
        self.enable_calibration_checkbox.toggled.connect(self._update_model_option_states)
        adv_layout.addWidget(self.enable_calibration_checkbox)

        # Row B: Per-head WT/MT masking
        self.per_head_mask_checkbox = QCheckBox("Override per-head masking (WT / MT)")
        self.per_head_mask_checkbox.setChecked(False)
        self.per_head_mask_checkbox.setToolTip(
            "Independently set --mask_strategy_wt and --mask_strategy_mt (replaces the symmetric Mask Strategy dropdown above)."
        )
        self.per_head_mask_checkbox.toggled.connect(self._update_model_option_states)
        adv_layout.addWidget(self.per_head_mask_checkbox)

        per_mask_row = QHBoxLayout()
        per_mask_row.addSpacing(18)
        per_mask_row.addWidget(QLabel("WT Mask:"))
        self.wt_mask_combobox = QComboBox()
        for _lbl, _val in [
            ("Checkpoint default", ""),
            ("none (unmasked)", "none"),
            ("marginal", "marginal"),
            ("independent", "independent"),
        ]:
            self.wt_mask_combobox.addItem(_lbl, _val)
        self.wt_mask_combobox.setToolTip("Wild-type pass masking strategy (--mask_strategy_wt).")
        self.wt_mask_combobox.currentIndexChanged.connect(self._update_sigma_zero_warning)
        per_mask_row.addWidget(self.wt_mask_combobox)

        per_mask_row.addSpacing(6)
        per_mask_row.addWidget(QLabel("MT Mask:"))
        self.mt_mask_combobox = QComboBox()
        for _lbl, _val in [
            ("Checkpoint default", ""),
            ("none (unmasked)", "none"),
            ("marginal", "marginal"),
            ("independent", "independent"),
        ]:
            self.mt_mask_combobox.addItem(_lbl, _val)
        self.mt_mask_combobox.setToolTip("Mutant-context pass masking strategy (--mask_strategy_mt).")
        self.mt_mask_combobox.currentIndexChanged.connect(self._update_sigma_zero_warning)
        per_mask_row.addWidget(self.mt_mask_combobox)
        per_mask_row.addStretch()
        adv_layout.addLayout(per_mask_row)

        # Row C: Per-head LoRA alpha
        self.per_head_alpha_checkbox = QCheckBox("Override per-head LoRA α (replaces tied σ)")
        self.per_head_alpha_checkbox.setChecked(False)
        self.per_head_alpha_checkbox.setToolTip(
            "Directly specify --lora_alpha_wt and --lora_alpha_mt instead of scaling both heads together with Sigma (σ)."
        )
        self.per_head_alpha_checkbox.toggled.connect(self._update_model_option_states)
        adv_layout.addWidget(self.per_head_alpha_checkbox)

        per_alpha_row = QHBoxLayout()
        per_alpha_row.addSpacing(18)
        per_alpha_row.addWidget(QLabel("WT α:"))
        self.lora_alpha_wt_spinbox = QDoubleSpinBox()
        self.lora_alpha_wt_spinbox.setRange(0.0, 1000.0)
        self.lora_alpha_wt_spinbox.setDecimals(2)
        self.lora_alpha_wt_spinbox.setSingleStep(0.5)
        self.lora_alpha_wt_spinbox.setValue(4.0)
        self.lora_alpha_wt_spinbox.setToolTip("Direct WT adapter LoRA alpha (--lora_alpha_wt).")
        self.lora_alpha_wt_spinbox.valueChanged.connect(self._update_sigma_zero_warning)
        per_alpha_row.addWidget(self.lora_alpha_wt_spinbox)

        per_alpha_row.addSpacing(8)
        per_alpha_row.addWidget(QLabel("MT α:"))
        self.lora_alpha_mt_spinbox = QDoubleSpinBox()
        self.lora_alpha_mt_spinbox.setRange(0.0, 1000.0)
        self.lora_alpha_mt_spinbox.setDecimals(2)
        self.lora_alpha_mt_spinbox.setSingleStep(0.5)
        self.lora_alpha_mt_spinbox.setValue(16.0)
        self.lora_alpha_mt_spinbox.setToolTip("Direct MT adapter LoRA alpha (--lora_alpha_mt).")
        self.lora_alpha_mt_spinbox.valueChanged.connect(self._update_sigma_zero_warning)
        per_alpha_row.addWidget(self.lora_alpha_mt_spinbox)
        per_alpha_row.addStretch()
        adv_layout.addLayout(per_alpha_row)

        # Row D: Optional manual calibration scale & bias overrides (WT / MT)
        self.manual_cal_checkbox = QCheckBox("Override calibration parameters (WT / MT scale & bias)")
        self.manual_cal_checkbox.setChecked(False)
        self.manual_cal_checkbox.setToolTip(
            "Opt-in manual overrides for WT and MT affine calibration parameters "
            "(--cal_scale_wt, --cal_bias_wt, --cal_scale_mt, --cal_bias_mt), applied after checkpoint loading."
        )
        self.manual_cal_checkbox.toggled.connect(self._update_model_option_states)
        adv_layout.addWidget(self.manual_cal_checkbox)

        cal_grid = QGridLayout()
        cal_grid.setContentsMargins(18, 0, 0, 0)
        cal_grid.setSpacing(4)

        cal_grid.addWidget(QLabel("WT Scale:"), 0, 0)
        self.cal_scale_wt_spinbox = QDoubleSpinBox()
        self.cal_scale_wt_spinbox.setRange(0.001, 100.0)
        self.cal_scale_wt_spinbox.setDecimals(4)
        self.cal_scale_wt_spinbox.setSingleStep(0.05)
        self.cal_scale_wt_spinbox.setValue(1.0)
        self.cal_scale_wt_spinbox.setToolTip("Manual WT calibration slope (> 0; --cal_scale_wt).")
        cal_grid.addWidget(self.cal_scale_wt_spinbox, 0, 1)

        cal_grid.addWidget(QLabel("WT Bias:"), 0, 2)
        self.cal_bias_wt_spinbox = QDoubleSpinBox()
        self.cal_bias_wt_spinbox.setRange(-100.0, 100.0)
        self.cal_bias_wt_spinbox.setDecimals(4)
        self.cal_bias_wt_spinbox.setSingleStep(0.05)
        self.cal_bias_wt_spinbox.setValue(0.0)
        self.cal_bias_wt_spinbox.setToolTip("Manual WT calibration bias (--cal_bias_wt).")
        cal_grid.addWidget(self.cal_bias_wt_spinbox, 0, 3)

        cal_grid.addWidget(QLabel("MT Scale:"), 1, 0)
        self.cal_scale_mt_spinbox = QDoubleSpinBox()
        self.cal_scale_mt_spinbox.setRange(0.001, 100.0)
        self.cal_scale_mt_spinbox.setDecimals(4)
        self.cal_scale_mt_spinbox.setSingleStep(0.05)
        self.cal_scale_mt_spinbox.setValue(1.0)
        self.cal_scale_mt_spinbox.setToolTip("Manual MT calibration slope (> 0; --cal_scale_mt).")
        cal_grid.addWidget(self.cal_scale_mt_spinbox, 1, 1)

        cal_grid.addWidget(QLabel("MT Bias:"), 1, 2)
        self.cal_bias_mt_spinbox = QDoubleSpinBox()
        self.cal_bias_mt_spinbox.setRange(-100.0, 100.0)
        self.cal_bias_mt_spinbox.setDecimals(4)
        self.cal_bias_mt_spinbox.setSingleStep(0.05)
        self.cal_bias_mt_spinbox.setValue(0.0)
        self.cal_bias_mt_spinbox.setToolTip("Manual MT calibration bias (--cal_bias_mt).")
        cal_grid.addWidget(self.cal_bias_mt_spinbox, 1, 3)

        cal_grid.setColumnStretch(1, 1)
        cal_grid.setColumnStretch(3, 1)
        adv_layout.addLayout(cal_grid)

        runtime_layout.addWidget(self.advanced_options_frame)

        screening_config_layout.addWidget(runtime_group)
        layout.addWidget(screening_config_group)

        # 5. Collapsible In-Panel Log Console
        log_header = QHBoxLayout()
        log_header.setSpacing(5)
        self.toggle_log_button = QPushButton("▸ Show Log Console")
        self.toggle_log_button.setCheckable(True)
        self.toggle_log_button.setChecked(False)
        self.toggle_log_button.setStyleSheet("text-align: left; padding: 3px 8px;")
        self.toggle_log_button.setToolTip("Show or hide live subprocess stdout/stderr output.")
        self.toggle_log_button.toggled.connect(self._toggle_log_console)
        log_header.addWidget(self.toggle_log_button)

        self.clear_log_button = QPushButton("Clear")
        self.clear_log_button.setVisible(False)
        self.clear_log_button.clicked.connect(lambda: self.log_console.clear())
        log_header.addWidget(self.clear_log_button)

        self.copy_log_button = QPushButton("Copy")
        self.copy_log_button.setVisible(False)
        self.copy_log_button.clicked.connect(self._copy_log_console)
        log_header.addWidget(self.copy_log_button)
        log_header.addStretch()
        layout.addLayout(log_header)

        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setLineWrapMode(_WRAP_WIDGET_WIDTH)
        self.log_console.setMaximumBlockCount(_MAX_LOG_LINES)
        self.log_console.setMinimumHeight(95)
        self.log_console.setMaximumHeight(140)
        self.log_console.setStyleSheet(
            "font-family: monospace; font-size: 11px; background-color: #1e1e1e; color: #e6e6e6;"
        )
        self.log_console.setVisible(False)
        layout.addWidget(self.log_console)

        layout.addStretch()

    def _build_viz_tab(self, parent_widget):
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        parent_widget.setLayout(layout)

        self.csv_label = QLabel("No CSV loaded.")
        self.csv_label.setWordWrap(True)
        self.csv_label.setStyleSheet(
            "background-color: #f4f6f8; border: 1px solid #d0d7de; border-radius: 3px; padding: 5px;"
        )
        layout.addWidget(self.csv_label)

        # 1. Target Configuration
        target_group = QGroupBox("Target Configuration (Synced with Screening)")
        target_layout = QHBoxLayout()
        target_layout.setSpacing(5)
        target_group.setLayout(target_layout)

        target_layout.addWidget(QLabel("Target Model:"))
        self.viz_model_combobox = QComboBox()
        self.viz_model_combobox.setSizePolicy(_SIZE_EXPANDING, _SIZE_FIXED)
        self.viz_model_combobox.currentIndexChanged.connect(self._on_viz_model_selected)
        target_layout.addWidget(self.viz_model_combobox, stretch=1)

        self.viz_refresh_models_button = QPushButton("Refresh")
        self.viz_refresh_models_button.setToolTip("Refresh the list of open ChimeraX atomic models and chains.")
        self.viz_refresh_models_button.clicked.connect(lambda: self._refresh_models())
        target_layout.addWidget(self.viz_refresh_models_button)

        target_layout.addWidget(QLabel("Chain:"))
        self.viz_chain_id_combobox = QComboBox()
        self.viz_chain_id_combobox.setEditable(True)
        self.viz_chain_id_combobox.setMaximumWidth(75)
        self.viz_chain_id_combobox.currentTextChanged.connect(self._on_viz_chain_changed)
        target_layout.addWidget(self.viz_chain_id_combobox)

        layout.addWidget(target_group)

        # 2. Display Mode and Priority
        mode_group = QGroupBox("Display Mode and Priority")
        mode_grid = QGridLayout()
        mode_grid.setSpacing(5)
        mode_grid.setColumnStretch(1, 1)
        mode_grid.setColumnStretch(3, 1)
        mode_group.setLayout(mode_grid)

        mode_grid.addWidget(QLabel("Mode:"), 0, 0)
        self.display_mode_combo = QComboBox()
        self.display_mode_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.display_mode_combo.setMinimumContentsLength(7)
        self.display_mode_combo.addItems(["Singles", "WT epistasis", "MT epistasis", "Top-M Ranked Pairs"])
        self.display_mode_combo.setToolTip(
            "Singles: top single mutant per residue. "
            "WT epistasis: Ala/Gly double- or higher-order mutant scan mapped on WT sidechains. "
            "MT epistasis: mutated double- or higher-order sidechains with epistasis pseudobonds (MST links for 3+ sites). "
            "Top-M Ranked Pairs: categorical Okabe-Ito color-coded Top-M multi-mutants with labels & legend."
        )
        self.display_mode_combo.currentTextChanged.connect(self._on_display_mode_changed)
        mode_grid.addWidget(self.display_mode_combo, 0, 1)

        mode_grid.addWidget(QLabel("Select Pairs By:"), 0, 2)
        self.pair_selection_combo = QComboBox()
        self.pair_selection_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.pair_selection_combo.setMinimumContentsLength(7)
        self.pair_selection_combo.addItems(["Epistasis", "Stability"])
        self.pair_selection_combo.setToolTip(
            "Threshold and rank double-mutant pairs by their epistasis score or total stability (combined_pred)."
        )
        mode_grid.addWidget(self.pair_selection_combo, 0, 3)

        mode_grid.addWidget(QLabel("Display Priority:"), 1, 0)
        self.display_priority_combo = QComboBox()
        self.display_priority_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.display_priority_combo.setMinimumContentsLength(7)
        self.display_priority_combo.addItems(["High score", "Low score", "Magnitude"])
        self.display_priority_combo.setToolTip("Ordering used when selecting Top-M pairs or Max Interactions per Position.")
        mode_grid.addWidget(self.display_priority_combo, 1, 1)

        mode_grid.addWidget(QLabel("Epistasis Metric:"), 1, 2)
        self.epi_metric_combo = QComboBox()
        self.epi_metric_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.epi_metric_combo.setMinimumContentsLength(7)
        self.epi_metric_combo.addItem("epi_pred (1× ensemble)", "epi_pred")
        self.epi_metric_combo.addItem("combined_dddg_pred", "combined_dddg_pred")
        self.epi_metric_combo.setToolTip(
            "epi_pred: authoritative 1x ensemble epistasis = comb(AB) - WT(AB) (default when present). "
            "combined_dddg_pred: additive-subtracted ΔΔΔG = comb(AB) - (comb(A) + comb(B)) (legacy fallback)."
        )
        mode_grid.addWidget(self.epi_metric_combo, 1, 3)

        layout.addWidget(mode_group)

        # 2b. Top-M Ranked Pairs Settings (shown ONLY when Mode == "Top-M Ranked Pairs")
        self.top_m_group = QGroupBox("Top-M Ranked Pairs Settings")
        top_m_grid = QGridLayout()
        top_m_grid.setSpacing(5)
        top_m_grid.setColumnStretch(3, 1)
        self.top_m_group.setLayout(top_m_grid)

        top_m_grid.addWidget(QLabel("Top M Pairs:"), 0, 0)
        self.top_m_pairs_spinbox = QSpinBox()
        self.top_m_pairs_spinbox.setRange(1, 12)
        self.top_m_pairs_spinbox.setValue(5)
        self.top_m_pairs_spinbox.setMaximumWidth(78)
        self.top_m_pairs_spinbox.setToolTip("Number of Top-M ranked double-mutant pairs to display (1–12).")
        top_m_grid.addWidget(self.top_m_pairs_spinbox, 0, 1)

        top_m_grid.addWidget(QLabel("Rank By:"), 0, 2)
        self.top_m_rank_by_combo = QComboBox()
        self.top_m_rank_by_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.top_m_rank_by_combo.setMinimumContentsLength(8)
        self.top_m_rank_by_combo.addItem("Combined ΔΔG", "combined_pred")
        self.top_m_rank_by_combo.addItem("Epistasis", "epi_score")
        self.top_m_rank_by_combo.addItem("Stage-1 Additive", "stage1_additive_pred")
        self.top_m_rank_by_combo.addItem("Rank Gain (ΔRank)", "rank_change")
        self.top_m_rank_by_combo.setToolTip("Metric used to rank Top-M double-mutant pairs.")
        top_m_grid.addWidget(self.top_m_rank_by_combo, 0, 3)

        top_m_grid.addWidget(QLabel("Connectors:"), 1, 0)
        self.top_m_connectors_combo = QComboBox()
        self.top_m_connectors_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.top_m_connectors_combo.setMinimumContentsLength(8)
        self.top_m_connectors_combo.addItem("Dashed (Subtle)", "dashed")
        self.top_m_connectors_combo.addItem("None (Labels Only)", "none")
        self.top_m_connectors_combo.addItem("Solid", "solid")
        self.top_m_connectors_combo.setToolTip("Style of Cα–Cα pair connectors drawn in 'ESM-MSR Ranked Pairs'.")
        top_m_grid.addWidget(self.top_m_connectors_combo, 1, 1, 1, 3)

        chk_grid = QGridLayout()
        chk_grid.setSpacing(4)
        self.top_m_disjoint_checkbox = QCheckBox("Disjoint residues")
        self.top_m_disjoint_checkbox.setChecked(True)
        self.top_m_disjoint_checkbox.setToolTip("Require each displayed pair to occupy distinct residue positions.")
        chk_grid.addWidget(self.top_m_disjoint_checkbox, 0, 0)

        self.top_m_labels_3d_checkbox = QCheckBox("3D Labels")
        self.top_m_labels_3d_checkbox.setChecked(True)
        self.top_m_labels_3d_checkbox.setToolTip("Draw concise color-matched 3D labels (#rank mut) at each mutated residue.")
        chk_grid.addWidget(self.top_m_labels_3d_checkbox, 0, 1)

        self.top_m_legend_2d_checkbox = QCheckBox("2D Legend")
        self.top_m_legend_2d_checkbox.setChecked(True)
        self.top_m_legend_2d_checkbox.setToolTip("Draw a stacked color-coded 2D legend in the top-left corner.")
        chk_grid.addWidget(self.top_m_legend_2d_checkbox, 1, 0)

        self.top_m_pub_lighting_checkbox = QCheckBox("Pub Lighting")
        self.top_m_pub_lighting_checkbox.setChecked(True)
        self.top_m_pub_lighting_checkbox.setToolTip("Apply white background, soft lighting, and crisp silhouettes.")
        chk_grid.addWidget(self.top_m_pub_lighting_checkbox, 1, 1)

        top_m_grid.addLayout(chk_grid, 2, 0, 1, 4)
        self.top_m_group.setVisible(False)
        layout.addWidget(self.top_m_group)

        # 3. Color Scale & Export (UI #5)
        scale_group = QGroupBox("Color Scale && Export")
        scale_layout = QVBoxLayout()
        scale_layout.setSpacing(5)
        scale_group.setLayout(scale_layout)

        pal_row = QHBoxLayout()
        pal_row.addWidget(QLabel("Palette:"))
        self.palette_combobox = QComboBox()
        self.palette_combobox.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.palette_combobox.setMinimumContentsLength(10)
        for key, spec in COLOR_PALETTES.items():
            self.palette_combobox.addItem(spec["label"], key)
        default_pal_idx = self.palette_combobox.findData(DEFAULT_PALETTE_KEY)
        if default_pal_idx >= 0:
            self.palette_combobox.setCurrentIndex(default_pal_idx)
        self.palette_combobox.setToolTip("Color scale used for 3D structure coloring, colorbar key, and 2D heatmap export.")
        pal_row.addWidget(self.palette_combobox, stretch=1)
        scale_layout.addLayout(pal_row)

        range_row = QHBoxLayout()
        self.auto_range_checkbox = QCheckBox("Auto Range")
        self.auto_range_checkbox.setChecked(True)
        self.auto_range_checkbox.setToolTip("Automatically compute colormap bounds from the loaded scores.")
        self.auto_range_checkbox.toggled.connect(self._on_auto_range_toggled)
        range_row.addWidget(self.auto_range_checkbox)

        range_row.addSpacing(4)
        range_row.addWidget(QLabel("Min:"))
        self.range_min_spinbox = QDoubleSpinBox()
        self.range_min_spinbox.setRange(-20.0, 20.0)
        self.range_min_spinbox.setSingleStep(0.5)
        self.range_min_spinbox.setValue(-3.0)
        self.range_min_spinbox.setMaximumWidth(92)
        self.range_min_spinbox.setEnabled(False)
        range_row.addWidget(self.range_min_spinbox)

        range_row.addSpacing(4)
        range_row.addWidget(QLabel("Max:"))
        self.range_max_spinbox = QDoubleSpinBox()
        self.range_max_spinbox.setRange(-20.0, 20.0)
        self.range_max_spinbox.setSingleStep(0.5)
        self.range_max_spinbox.setValue(3.0)
        self.range_max_spinbox.setMaximumWidth(92)
        self.range_max_spinbox.setEnabled(False)
        range_row.addWidget(self.range_max_spinbox)
        range_row.addStretch()
        scale_layout.addLayout(range_row)

        export_row = QHBoxLayout()
        self.export_heatmap_button = QPushButton("Export 2D Heatmap...")
        self.export_heatmap_button.setEnabled(False)
        self.export_heatmap_button.setToolTip("Export a publication-quality 20 × L single-mutant ΔΔG heatmap (PNG/PDF/SVG).")
        self.export_heatmap_button.clicked.connect(self._handle_export_heatmap)
        export_row.addWidget(self.export_heatmap_button)

        self.export_pair_card_button = QPushButton("Export Pair Card...")
        self.export_pair_card_button.setEnabled(False)
        self.export_pair_card_button.setToolTip("Export a publication legend card for the Top-M categorically colored double mutants.")
        self.export_pair_card_button.clicked.connect(self._handle_export_pair_card)
        export_row.addWidget(self.export_pair_card_button)
        export_row.addStretch()
        scale_layout.addLayout(export_row)

        layout.addWidget(scale_group)

        # 4. Interactive Ranked Results Table (UI #1)
        results_group = QGroupBox("Ranked Results")
        results_layout = QVBoxLayout()
        results_layout.setSpacing(4)
        results_group.setLayout(results_layout)

        res_top_row = QHBoxLayout()
        res_top_row.setSpacing(4)
        self.results_filter_edit = QLineEdit()
        self.results_filter_edit.setPlaceholderText("Filter mutation / residue...")
        self.results_filter_edit.setToolTip("Filter displayed rows by mutation name or residue number (e.g. A12V or 45).")
        self.results_filter_edit.textChanged.connect(self._populate_results_table)
        res_top_row.addWidget(self.results_filter_edit, stretch=1)

        res_top_row.addWidget(QLabel("View:"))
        self.results_view_combo = QComboBox()
        self.results_view_combo.setSizeAdjustPolicy(_COMBO_ADJUST_MIN)
        self.results_view_combo.setMinimumContentsLength(7)
        self.results_view_combo.addItems(["Auto", "Ranked Pairs", "All Singles", "All Doubles"])
        self.results_view_combo.currentTextChanged.connect(self._populate_results_table)
        res_top_row.addWidget(self.results_view_combo)
        results_layout.addLayout(res_top_row)

        res_btn_row = QHBoxLayout()
        res_btn_row.setSpacing(5)
        self.isolate_pair_button = QPushButton("Isolate Pair")
        self.isolate_pair_button.setEnabled(False)
        self.isolate_pair_button.setToolTip("Spotlight only the selected Top-M pair in 3D and zoom camera to its residues.")
        self.isolate_pair_button.clicked.connect(self._handle_isolate_selected_pair)
        res_btn_row.addWidget(self.isolate_pair_button)

        self.show_all_pairs_button = QPushButton("Show All")
        self.show_all_pairs_button.setEnabled(False)
        self.show_all_pairs_button.setToolTip("Restore all Top-M ranked pairs and reset camera view.")
        self.show_all_pairs_button.clicked.connect(self.show_all_pairs)
        res_btn_row.addWidget(self.show_all_pairs_button)

        self.results_count_label = QLabel("")
        self.results_count_label.setStyleSheet("color: #555555; font-size: 11px;")
        res_btn_row.addWidget(self.results_count_label)
        res_btn_row.addStretch()
        results_layout.addLayout(res_btn_row)

        self.results_table = QTableWidget(0, 6)
        self.results_table.setMinimumHeight(110)
        self.results_table.setMaximumHeight(210)
        self.results_table.setEditTriggers(_NO_EDIT_TRIGGERS)
        self.results_table.setSelectionBehavior(_SELECT_ROWS)
        self.results_table.setSelectionMode(_SINGLE_SELECTION)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setSortingEnabled(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.cellClicked.connect(self._on_results_row_clicked)
        results_layout.addWidget(self.results_table)

        layout.addWidget(results_group)

        # 5. Global Filters
        filters_group = QGroupBox("Global Filters")
        filters_layout = QHBoxLayout()
        filters_layout.setSpacing(8)

        self.exclude_wt_cys_checkbox = QCheckBox("No WT Cys")
        self.exclude_wt_cys_checkbox.setToolTip("Exclude mutations whose wild-type residue is Cysteine (C).")
        self.exclude_wt_pro_checkbox = QCheckBox("No WT Pro")
        self.exclude_wt_pro_checkbox.setToolTip("Exclude mutations whose wild-type residue is Proline (P).")
        self.exclude_mut_cys_checkbox = QCheckBox("No Mut Cys")
        self.exclude_mut_cys_checkbox.setChecked(True)
        self.exclude_mut_cys_checkbox.setToolTip(
            "Exclude mutations introducing Cysteine (C). Enabled by default to avoid "
            "MegaScale protease-assay cysteine over-stabilization bias; uncheck to inspect or engineer cysteines."
        )
        self.exclude_mut_pro_checkbox = QCheckBox("No Mut Pro")
        self.exclude_mut_pro_checkbox.setToolTip("Exclude mutations introducing Proline (P).")

        filters_layout.addWidget(self.exclude_wt_cys_checkbox)
        filters_layout.addWidget(self.exclude_wt_pro_checkbox)
        filters_layout.addWidget(self.exclude_mut_cys_checkbox)
        filters_layout.addWidget(self.exclude_mut_pro_checkbox)
        filters_layout.addStretch()

        filters_group.setLayout(filters_layout)
        layout.addWidget(filters_group)

        # 6. Score Selection
        score_group = QGroupBox("Score Selection (Additive Base)")
        score_layout = QVBoxLayout()
        score_layout.setSpacing(3)
        score_group.setLayout(score_layout)

        self.viz_score_btn_group = QButtonGroup()

        self.radio_dual_view = QRadioButton("Dual-view predictions (recommended; required for epistasis)")
        self.radio_dual_view.setToolTip("Uses combined_pred (WT + MT dual-view ensemble).")
        self.viz_score_btn_group.addButton(self.radio_dual_view)
        score_layout.addWidget(self.radio_dual_view)

        self.radio_wt_lora = QRadioButton("WT LoRA predictions (additive)")
        self.radio_wt_lora.setToolTip("Uses wt_lora_pred (fast WT-only pass; always available including --skip_reverse).")
        self.viz_score_btn_group.addButton(self.radio_wt_lora)
        score_layout.addWidget(self.radio_wt_lora)

        self.radio_mt_lora = QRadioButton("MT LoRA predictions (not recommended)")
        self.radio_mt_lora.setToolTip("Uses mt_lora_pred (MT-only pass; not available with --skip_reverse).")
        self.viz_score_btn_group.addButton(self.radio_mt_lora)
        score_layout.addWidget(self.radio_mt_lora)

        self.radio_dual_view.setChecked(True)
        layout.addWidget(score_group)

        # 7. Thresholds, Contacts, and Networks
        tcn_group = QGroupBox("Global Thresholds and Networks (kcal/mol, positive = stabilizing)")
        tcn_layout = QVBoxLayout()
        tcn_layout.setSpacing(5)

        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("Pos Threshold:"))
        self.pos_threshold_spinbox = QDoubleSpinBox()
        self.pos_threshold_spinbox.setRange(0.0, 1000.0)
        self.pos_threshold_spinbox.setSingleStep(0.05)
        self.pos_threshold_spinbox.setValue(0.5)
        self.pos_threshold_spinbox.setToolTip(
            "Display mutations/pairs with score >= Pos Threshold (kcal/mol; positive = stabilizing)."
        )
        thresh_row.addWidget(self.pos_threshold_spinbox)

        thresh_row.addSpacing(8)
        thresh_row.addWidget(QLabel("Neg Threshold:"))
        self.neg_threshold_spinbox = QDoubleSpinBox()
        self.neg_threshold_spinbox.setRange(-1000.0, 0.0)
        self.neg_threshold_spinbox.setSingleStep(0.05)
        self.neg_threshold_spinbox.setValue(-10.0)
        self.neg_threshold_spinbox.setToolTip(
            "Display mutations/pairs with score <= Neg Threshold (kcal/mol; negative = destabilizing)."
        )
        thresh_row.addWidget(self.neg_threshold_spinbox)
        thresh_row.addStretch()
        tcn_layout.addLayout(thresh_row)

        nontarget_row = QHBoxLayout()
        nontarget_row.addWidget(QLabel("Non-Target Chain Transp %:"))
        self.non_target_alpha_spinbox = QSpinBox()
        self.non_target_alpha_spinbox.setRange(0, 100)
        self.non_target_alpha_spinbox.setSingleStep(10)
        self.non_target_alpha_spinbox.setValue(90)
        self.non_target_alpha_spinbox.setToolTip("Transparency (0-100%) applied to chains other than the Target Chain.")
        self.non_target_alpha_spinbox.valueChanged.connect(self._on_transp_changed)
        nontarget_row.addWidget(self.non_target_alpha_spinbox)

        self.hide_non_target_chains_checkbox = QCheckBox("Hide Fully")
        self.hide_non_target_chains_checkbox.setToolTip("Completely hide non-target chains in the active model.")
        self.hide_non_target_chains_checkbox.toggled.connect(self._on_hide_fully_toggled)
        nontarget_row.addWidget(self.hide_non_target_chains_checkbox)
        nontarget_row.addStretch()
        tcn_layout.addLayout(nontarget_row)

        net_row = QHBoxLayout()
        net_row.addWidget(QLabel("Max Interactions / Pos:"))
        self.epi_max_edges = QSpinBox()
        self.epi_max_edges.setRange(1, 20)
        self.epi_max_edges.setValue(1)
        self.epi_max_edges.setToolTip("Maximum number of epistasis pseudobond connections drawn per residue position.")
        net_row.addWidget(self.epi_max_edges)
        net_row.addStretch()
        tcn_layout.addLayout(net_row)

        self.color_backbone_checkbox = QCheckBox("Color Backbone by Highest Additive ΔΔG")
        self.color_backbone_checkbox.setChecked(True)
        self.color_backbone_checkbox.setToolTip("Color the target chain ribbon by each residue's best single-mutant ΔΔG.")
        tcn_layout.addWidget(self.color_backbone_checkbox)

        contacts_row = QHBoxLayout()
        self.show_nearby_checkbox = QCheckBox("Nearby atoms within:")
        self.show_nearby_checkbox.setChecked(False)
        self.show_nearby_checkbox.setToolTip("Highlight WT atoms and residues contacting displayed mutant sidechains (or Gly CA).")
        contacts_row.addWidget(self.show_nearby_checkbox)

        self.nearby_distance_spinbox = QDoubleSpinBox()
        self.nearby_distance_spinbox.setRange(0.0, 50.0)
        self.nearby_distance_spinbox.setSingleStep(0.5)
        self.nearby_distance_spinbox.setValue(3.0)
        self.nearby_distance_spinbox.setEnabled(False)
        contacts_row.addWidget(self.nearby_distance_spinbox)

        contacts_row.addWidget(QLabel("Å"))
        contacts_row.addSpacing(6)

        self.exclude_nearby_backbone_checkbox = QCheckBox("Exclude backbone")
        self.exclude_nearby_backbone_checkbox.setChecked(True)
        self.exclude_nearby_backbone_checkbox.setToolTip("Exclude N, CA, C, O, OXT atoms when finding contacting atoms.")
        contacts_row.addWidget(self.exclude_nearby_backbone_checkbox)
        contacts_row.addStretch()
        tcn_layout.addLayout(contacts_row)

        tcn_group.setLayout(tcn_layout)
        layout.addWidget(tcn_group)

        self.show_nearby_checkbox.toggled.connect(self._on_show_nearby_toggled)

        # 8. Consolidated Rendering and Styling (compact 6-column grid fits ~440px with zero clipping)
        styling_group = QGroupBox("Rendering and Styling")
        style_grid = QGridLayout()
        style_grid.setSpacing(4)
        style_grid.setColumnStretch(1, 1)
        styling_group.setLayout(style_grid)

        for col_idx, header in enumerate(["Element", "Color (name/#hex)", "", "Style", "Transp %", "Hide"]):
            lbl = QLabel(header)
            lbl.setStyleSheet("font-weight: bold; font-size: 11px;")
            style_grid.addWidget(lbl, 0, col_idx)

        # WT row
        style_grid.addWidget(QLabel("WT:"), 1, 0)
        self.wt_color_edit = QLineEdit("white")
        self.wt_color_edit.setMinimumWidth(65)
        style_grid.addWidget(self.wt_color_edit, 1, 1)
        self.wt_color_btn = self._create_color_swatch(self.wt_color_edit, "white")
        style_grid.addWidget(self.wt_color_btn, 1, 2)
        self.wt_style_combo = QComboBox()
        self.wt_style_combo.addItems(["stick", "ball", "sphere", "wire"])
        style_grid.addWidget(self.wt_style_combo, 1, 3)
        self.wt_stick_alpha_spinbox = QSpinBox()
        self.wt_stick_alpha_spinbox.setRange(0, 100)
        self.wt_stick_alpha_spinbox.setValue(100)
        style_grid.addWidget(self.wt_stick_alpha_spinbox, 1, 4)
        self.wt_hide_checkbox = QCheckBox("")
        self.wt_hide_checkbox.setToolTip("Hide WT sidechains completely.")
        self.wt_hide_checkbox.setChecked(True)
        style_grid.addWidget(self.wt_hide_checkbox, 1, 5)

        # Mutant row
        style_grid.addWidget(QLabel("Mutant:"), 2, 0)
        self.mut_color_edit = QLineEdit("")
        self.mut_color_edit.setMinimumWidth(65)
        self.mut_color_edit.setPlaceholderText("Blank = score")
        self.mut_color_edit.setToolTip("Leave blank to color mutant sidechains by additive ΔΔG score; or enter a color name/#hex.")
        style_grid.addWidget(self.mut_color_edit, 2, 1)
        self.mut_color_btn = self._create_color_swatch(self.mut_color_edit, "")
        style_grid.addWidget(self.mut_color_btn, 2, 2)
        self.mut_style_combo = QComboBox()
        self.mut_style_combo.addItems(["stick", "ball", "sphere", "wire"])
        style_grid.addWidget(self.mut_style_combo, 2, 3)
        self.mut_stick_alpha_spinbox = QSpinBox()
        self.mut_stick_alpha_spinbox.setRange(0, 100)
        self.mut_stick_alpha_spinbox.setValue(0)
        style_grid.addWidget(self.mut_stick_alpha_spinbox, 2, 4)
        self.mut_hide_checkbox = QCheckBox("")
        self.mut_hide_checkbox.setToolTip("Hide mutant sidechains completely.")
        self.mut_hide_checkbox.setChecked(False)
        style_grid.addWidget(self.mut_hide_checkbox, 2, 5)

        # Nearby Atom row
        style_grid.addWidget(QLabel("Near Atom:"), 3, 0)
        self.nearby_atom_color_edit = QLineEdit("orange")
        self.nearby_atom_color_edit.setMinimumWidth(65)
        style_grid.addWidget(self.nearby_atom_color_edit, 3, 1)
        self.nearby_atom_color_btn = self._create_color_swatch(self.nearby_atom_color_edit, "orange")
        style_grid.addWidget(self.nearby_atom_color_btn, 3, 2)
        self.nearby_atom_style_combo = QComboBox()
        self.nearby_atom_style_combo.addItems(["ball", "sphere", "stick", "wire"])
        style_grid.addWidget(self.nearby_atom_style_combo, 3, 3)
        self.nearby_atom_alpha_spinbox = QSpinBox()
        self.nearby_atom_alpha_spinbox.setRange(0, 100)
        self.nearby_atom_alpha_spinbox.setValue(0)
        style_grid.addWidget(self.nearby_atom_alpha_spinbox, 3, 4)

        # Nearby Residue row
        style_grid.addWidget(QLabel("Near Res:"), 4, 0)
        self.nearby_res_color_edit = QLineEdit("grey")
        self.nearby_res_color_edit.setMinimumWidth(65)
        style_grid.addWidget(self.nearby_res_color_edit, 4, 1)
        self.nearby_res_color_btn = self._create_color_swatch(self.nearby_res_color_edit, "grey")
        style_grid.addWidget(self.nearby_res_color_btn, 4, 2)
        self.nearby_res_style_combo = QComboBox()
        self.nearby_res_style_combo.addItems(["stick", "ball", "sphere", "wire"])
        style_grid.addWidget(self.nearby_res_style_combo, 4, 3)
        self.nearby_res_alpha_spinbox = QSpinBox()
        self.nearby_res_alpha_spinbox.setRange(0, 100)
        self.nearby_res_alpha_spinbox.setValue(80)
        style_grid.addWidget(self.nearby_res_alpha_spinbox, 4, 4)
        self.nearby_hide_checkbox = QCheckBox("")
        self.nearby_hide_checkbox.setToolTip("Hide nearby contacting atoms and residues.")
        self.nearby_hide_checkbox.setChecked(False)
        style_grid.addWidget(self.nearby_hide_checkbox, 4, 5)

        layout.addWidget(styling_group)
        layout.addStretch()

        # Connections for Styling
        self.wt_stick_alpha_spinbox.valueChanged.connect(self._on_wt_transp_changed)
        self.wt_hide_checkbox.toggled.connect(self._on_wt_hide_toggled)
        self.mut_stick_alpha_spinbox.valueChanged.connect(self._on_mut_transp_changed)
        self.mut_hide_checkbox.toggled.connect(self._on_mut_hide_toggled)
        self.nearby_atom_alpha_spinbox.valueChanged.connect(self._on_nearby_transp_changed)
        self.nearby_res_alpha_spinbox.valueChanged.connect(self._on_nearby_transp_changed)
        self.nearby_hide_checkbox.toggled.connect(self._on_nearby_hide_toggled)

        self._on_display_mode_changed()
        self._on_show_nearby_toggled(self.show_nearby_checkbox.isChecked())

    # ---------------- Sync Helpers -----------------
    def _sync_top_m_from_io(self, val):
        if self.top_m_pairs_spinbox.value() != val:
            self.top_m_pairs_spinbox.blockSignals(True)
            self.top_m_pairs_spinbox.setValue(val)
            self.top_m_pairs_spinbox.blockSignals(False)

    def _sync_top_m_from_viz(self, val):
        if self.fast_top_m_spinbox.value() != val:
            self.fast_top_m_spinbox.blockSignals(True)
            self.fast_top_m_spinbox.setValue(val)
            self.fast_top_m_spinbox.blockSignals(False)

    def _on_auto_range_toggled(self, checked):
        self.range_min_spinbox.setEnabled(not checked)
        self.range_max_spinbox.setEnabled(not checked)

    def _get_active_palette(self):
        key = self.palette_combobox.currentData() if hasattr(self, "palette_combobox") else DEFAULT_PALETTE_KEY
        return get_color_palette(key)

    def _get_score_range_for_values(self, values, palette_spec):
        auto = self.auto_range_checkbox.isChecked() if hasattr(self, "auto_range_checkbox") else True
        m_min = self.range_min_spinbox.value() if not auto else None
        m_max = self.range_max_spinbox.value() if not auto else None
        return compute_score_range(values, palette_spec, auto_range=auto, manual_min=m_min, manual_max=m_max)

    # ---------------- Conda / Venv Auto-Detection (UI #7) -----------------
    def _handle_auto_detect_python_env(self):
        base_repo = self.base_repo_path_edit.text().strip() if hasattr(self, "base_repo_path_edit") else self.base_repo_path
        envs = discover_python_environments(base_repo_path=base_repo or None)
        self._discovered_envs = envs

        self.detected_env_combo.blockSignals(True)
        self.detected_env_combo.clear()
        for e in envs:
            self.detected_env_combo.addItem(e.label, e.python_path)
        self.detected_env_combo.blockSignals(False)

        if not envs:
            self.detected_env_label.setVisible(False)
            self.detected_env_combo.setVisible(False)
            self._set_status("No local conda or virtualenv Python environments detected on disk.", level="warning")
            return

        self.detected_env_label.setVisible(True)
        self.detected_env_combo.setVisible(True)

        top = envs[0]
        self.detected_env_combo.blockSignals(True)
        self.detected_env_combo.setCurrentIndex(0)
        self.detected_env_combo.blockSignals(False)

        self.python_env = top.python_path
        self.python_env_edit.setText(top.python_path)
        self.settings.setValue("python_env", top.python_path)
        self._set_status(
            f"Detected {len(envs)} Python env(s); selected {top.name} ({top.python_path}).",
            level="success",
        )
        self._append_log(f"[Auto-Detect] Found {len(envs)} env(s); top pick: {top.label}")

    def _on_detected_env_selected(self, index):
        if index < 0:
            return
        py_path = self.detected_env_combo.itemData(index)
        if py_path:
            self.python_env = py_path
            self.python_env_edit.setText(py_path)
            self.settings.setValue("python_env", py_path)
            self._set_status(f"Selected Python env: {self.detected_env_combo.currentText()}", level="info")

    def _auto_select_ready_python_env_on_init(self):
        """On first launch, silently pick an already-installed healthy ESM-MSR env if present on disk."""
        base_repo = self._current_base_repo()
        cur_env = self.python_env_edit.text().strip() if hasattr(self, "python_env_edit") else self.python_env
        cur_is_ready = False
        cur_is_healthy = False
        if cur_env:
            prog, _bargs, err = resolve_python_command(cur_env, base_repo)
            if prog and not err and os.path.isfile(prog):
                health = inspect_python_env_health(prog)
                cur_is_ready = bool(health["has_esm"] and health["has_torch"])
                cur_is_healthy = bool(health["healthy"])
                if cur_is_ready and cur_is_healthy:
                    return
        envs = discover_python_environments(base_repo_path=base_repo or None)
        self._discovered_envs = envs
        healthy_ready = [e for e in envs if e.healthy and e.has_esm and e.has_torch]
        if healthy_ready:
            top = healthy_ready[0]
            self.python_env = top.python_path
            if hasattr(self, "python_env_edit"):
                self.python_env_edit.setText(top.python_path)
            self.settings.setValue("python_env", top.python_path)
            self.session.logger.info(f"Auto-selected ready Python environment on startup: {top.label}")
            return
        if cur_is_ready:
            # Keep user's configured (unhealthy) env visible so _refresh_python_env_status shows Repair banner
            return
        ready = [e for e in envs if e.has_esm and e.has_torch]
        if ready:
            top = ready[0]
            self.python_env = top.python_path
            if hasattr(self, "python_env_edit"):
                self.python_env_edit.setText(top.python_path)
            self.settings.setValue("python_env", top.python_path)
            self.session.logger.info(f"Auto-selected Python environment on startup (needs repair): {top.label}")

    def _refresh_python_env_status(self, *_args):
        """Update the inline environment readiness badge / first-run one-click setup banner."""
        if self._closing or not hasattr(self, "env_status_frame"):
            return
        base_repo = self._current_base_repo()
        raw_env = self.python_env_edit.text().strip() if hasattr(self, "python_env_edit") else self.python_env
        if not raw_env:
            self.env_status_frame.setStyleSheet(
                "QFrame#esmMsrEnvBanner { background-color: #e8f4fd; border: 1px solid #90caf9; border-radius: 4px; }"
            )
            self.env_status_label.setStyleSheet("color: #0d47a1; font-size: 11px; border: none; background: transparent;")
            self.env_status_label.setText(
                "No ESM-MSR Python environment detected yet — live predictions need a one-time setup "
                "(Tab 2 visualization works immediately)."
            )
            self.env_banner_setup_btn.setText("One-Click Setup...")
            self.env_banner_setup_btn.setVisible(True)
            return
        prog, base_args, err = resolve_python_command(raw_env, base_repo)

        is_conda_name = bool(prog and not err and base_args and "run" in base_args and "-n" in base_args)
        if prog and not err and os.path.isfile(prog) and not is_conda_name:
            norm_prog = os.path.normpath(os.path.abspath(prog))
            if self._runtime_broken_env and self._runtime_broken_env != norm_prog:
                self._runtime_broken_env = ""
                self._runtime_broken_reason = ""
            health = inspect_python_env_health(prog)
            has_msr = bool(health["has_esm_msr"])
            has_esm = bool(health["has_esm"])
            has_torch = bool(health["has_torch"])
            env_parent = os.path.dirname(prog)
            env_name = (
                os.path.basename(os.path.dirname(env_parent))
                if os.path.basename(env_parent).lower() in ("bin", "scripts")
                else os.path.basename(env_parent)
            )
            if has_esm and has_torch:
                issue_txt = ""
                if not health["healthy"]:
                    issue_txt = health["summary"]
                elif self._runtime_broken_env == norm_prog and self._runtime_broken_reason:
                    issue_txt = self._runtime_broken_reason
                if issue_txt:
                    self.env_status_frame.setStyleSheet(
                        "QFrame#esmMsrEnvBanner { background-color: #fff8e1; border: 1px solid #f0c36d; border-radius: 4px; }"
                    )
                    self.env_status_label.setStyleSheet("color: #7c5200; font-size: 11px; border: none; background: transparent;")
                    self.env_status_label.setText(
                        f"Environment '{env_name}' may be contaminated/outdated: {issue_txt}. "
                        "Click Repair / Clean Setup to build a fresh isolated msr_venv."
                    )
                    self.env_banner_setup_btn.setText("Repair / Clean Setup...")
                    self.env_banner_setup_btn.setVisible(True)
                    return
                pkgs = [p for p, ok in (("esm_msr", has_msr), ("esm", has_esm), ("torch", has_torch)) if ok]
                self.env_status_frame.setStyleSheet("QFrame#esmMsrEnvBanner { background: transparent; border: none; }")
                self.env_status_label.setStyleSheet("color: #1b7a3d; font-size: 11px; border: none; background: transparent;")
                self.env_status_label.setText(f"✓ Python env ready ({env_name}: {', '.join(pkgs)})")
                self.env_banner_setup_btn.setText("One-Click Setup...")
                self.env_banner_setup_btn.setVisible(False)
                return
            missing = [p for p, ok in (("torch", has_torch), ("esm", has_esm)) if not ok]
            self.env_status_frame.setStyleSheet(
                "QFrame#esmMsrEnvBanner { background-color: #fff8e1; border: 1px solid #f0c36d; border-radius: 4px; }"
            )
            self.env_status_label.setStyleSheet("color: #7c5200; font-size: 11px; border: none; background: transparent;")
            self.env_status_label.setText(
                f"Selected Python env is missing {', '.join(missing)}. "
                "Click One-Click Setup to install (or Auto-Detect an existing env)."
            )
            self.env_banner_setup_btn.setText("One-Click Setup...")
            self.env_banner_setup_btn.setVisible(True)
            return

        if is_conda_name:
            self.env_status_frame.setStyleSheet("QFrame#esmMsrEnvBanner { background: transparent; border: none; }")
            self.env_status_label.setStyleSheet("color: #555555; font-size: 11px; border: none; background: transparent;")
            self.env_status_label.setText(f"Using conda environment '{raw_env}' via conda run.")
            self.env_banner_setup_btn.setText("One-Click Setup...")
            self.env_banner_setup_btn.setVisible(False)
            return

        # Environment does not exist yet -> show clean first-run setup banner
        self.env_status_frame.setStyleSheet(
            "QFrame#esmMsrEnvBanner { background-color: #e8f4fd; border: 1px solid #90caf9; border-radius: 4px; }"
        )
        self.env_status_label.setStyleSheet("color: #0d47a1; font-size: 11px; border: none; background: transparent;")
        self.env_status_label.setText(
            "No ESM-MSR Python environment detected yet — live predictions need a one-time setup "
            "(Tab 2 visualization works immediately)."
        )
        self.env_banner_setup_btn.setText("One-Click Setup...")
        self.env_banner_setup_btn.setVisible(True)

    def _offer_env_setup_if_missing(self, reason: str) -> bool:
        """In interactive GUI mode, offer to launch the one-click Environment Setup dialog."""
        ui = getattr(self.session, "ui", None)
        is_gui = bool(getattr(ui, "is_gui", False))
        if not is_gui or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return False
        parent = getattr(ui, "main_window", None)
        reply = QMessageBox.question(
            parent,
            "Set Up ESM-MSR Environment?",
            f"{reason}\n\n"
            "Would you like ChimeraX-ESM-MSR to create an isolated Python environment (msr_venv) "
            "and install PyTorch + ESM-MSR automatically now?",
            _MSGBOX_YES | _MSGBOX_NO,
            _MSGBOX_YES,
        )
        if reply == _MSGBOX_YES:
            self._handle_open_env_setup_dialog()
        return True

    # ---------------- Validation & UI State Sync -----------------
    def _on_checkpoint_text_edited(self, _text):
        """Clear LoRA config when the user edits the checkpoint path and sync QSettings."""
        if self.config_file_edit.text():
            self.config_file_edit.clear()
        self.config_file = ""
        self.settings.setValue("config_file", "")

    def _resolve_effective_backbone(self) -> str:
        """Resolve effective backbone from explicit Base Model selector or active checkpoint hparams.yaml."""
        if hasattr(self, "backbone_combobox"):
            explicit = str(self.backbone_combobox.currentData() or "").strip()
            if explicit:
                return normalize_backbone_name(explicit)
        if hasattr(self, "zero_shot_checkbox") and self.zero_shot_checkbox.isChecked():
            return "esm3_sm_open_v0"
        base_repo = self._current_base_repo()
        ckpt_raw = self.checkpoint_path_edit.text().strip() if hasattr(self, "checkpoint_path_edit") else ""
        cfg_raw = self.config_file_edit.text().strip() if hasattr(self, "config_file_edit") else ""
        is_hf_ckpt = ckpt_raw.lower().startswith("hf://")
        if is_hf_ckpt:
            hinted = infer_backbone_from_hf_uri(ckpt_raw)
            if hinted:
                return hinted
        ckpt = "" if is_hf_ckpt else (resolve_user_path(ckpt_raw, base_repo) if ckpt_raw else "")
        cfg = resolve_user_path(cfg_raw, base_repo) if cfg_raw else ""
        return read_hparams_backbone(config_path=cfg, checkpoint_path=ckpt, default="esm3_sm_open_v0")

    def _current_base_repo(self) -> str:
        if hasattr(self, "base_repo_path_edit"):
            txt = self.base_repo_path_edit.text().strip()
            if txt:
                return txt
        return self.base_repo_path or ""

    @staticmethod
    def _has_nvidia_smi() -> bool:
        if shutil.which("nvidia-smi"):
            return True
        if platform.system() == "Windows":
            candidates = [
                os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
                os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
            ]
            return any(os.path.isfile(p) for p in candidates)
        return False

    def _detect_default_device(self) -> str:
        saved = str(self.settings.value("compute_device", "") or "").strip()
        if saved:
            return saved
        sys_name = platform.system()
        if sys_name == "Darwin":
            # Default to CPU on macOS (both Apple Silicon and Intel) because upstream ESM3
            # autocast / geometric attention can fail on PyTorch MPS backends.
            return "cpu"
        if self._has_nvidia_smi():
            return "cuda"
        return "cpu"

    def _settings_bool(self, key: str, default: bool = False) -> bool:
        raw = self.settings.value(key, default)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)):
            return bool(raw)
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off", ""):
                return False
        return bool(default)

    def _init_compute_defaults(self):
        if not hasattr(self, "device_combobox"):
            return
        dev = self._detect_default_device()
        didx = self.device_combobox.findText(dev)
        if didx >= 0:
            self.device_combobox.blockSignals(True)
            self.device_combobox.setCurrentIndex(didx)
            self.device_combobox.blockSignals(False)
        saved_dtype = str(self.settings.value("compute_dtype", "") or "").strip()
        if saved_dtype:
            tidx = self.model_dtype_combobox.findText(saved_dtype)
            if tidx >= 0:
                self.model_dtype_combobox.blockSignals(True)
                self.model_dtype_combobox.setCurrentIndex(tidx)
                self.model_dtype_combobox.blockSignals(False)
        saved_bs = self.settings.value("compute_batch_size", None)
        if saved_bs is not None:
            try:
                bs_int = int(saved_bs)
                if 1 <= bs_int <= 512:
                    self.batch_size_spinbox.setValue(bs_int)
            except (TypeError, ValueError):
                pass
        if hasattr(self, "keep_model_cached_checkbox"):
            # Default strictly OFF unless explicitly enabled previously
            cached_on = self._settings_bool("model_cache_enabled", False)
            self.keep_model_cached_checkbox.blockSignals(True)
            self.keep_model_cached_checkbox.setChecked(cached_on)
            self.keep_model_cached_checkbox.blockSignals(False)
        if hasattr(self, "cache_idle_policy_combobox"):
            saved_pol = str(self.settings.value("model_cache_idle_policy", "offload_ram") or "offload_ram").strip()
            pidx = self.cache_idle_policy_combobox.findData(saved_pol)
            if pidx >= 0:
                self.cache_idle_policy_combobox.blockSignals(True)
                self.cache_idle_policy_combobox.setCurrentIndex(pidx)
                self.cache_idle_policy_combobox.blockSignals(False)
        if hasattr(self, "cache_timeout_spinbox"):
            saved_to = self.settings.value("model_cache_timeout_min", 10)
            try:
                to_int = int(saved_to)
                if 0 <= to_int <= 120:
                    self.cache_timeout_spinbox.blockSignals(True)
                    self.cache_timeout_spinbox.setValue(to_int)
                    self.cache_timeout_spinbox.blockSignals(False)
            except (TypeError, ValueError):
                pass
        self._refresh_cache_ui_state()

    def _update_compute_warning(self, *_args):
        if self._closing or not hasattr(self, "compute_warning_label"):
            return
        dev = self.device_combobox.currentText()
        dtype = self.model_dtype_combobox.currentText()
        eff_bb = self._resolve_effective_backbone()
        is_esmc = is_esmc_backbone_name(eff_bb)
        msg = ""
        if dev == "cpu" and (dtype == "float16" or (dtype == "bfloat16" and not is_esmc)):
            msg = (
                f"Warning: '{dtype}' is not supported for {BASE_MODEL_SPECS.get(eff_bb, {}).get('short_name', eff_bb)} on CPU. "
                "Switch Precision to 'float32' when using CPU."
            )
        elif dev == "mps":
            msg = (
                "Note: Apple Metal ('mps') is experimental with ESM3/ESMC and may fail on unsupported ops or autocast. "
                "Switch Device to 'cpu' (default on macOS) if you encounter MPS errors."
            )
        elif dev.startswith("cuda") and platform.system() == "Darwin":
            msg = "Note: NVIDIA CUDA is unavailable on macOS; select 'cpu' (recommended)."
        elif dev.startswith("cuda") and not self._has_nvidia_smi():
            msg = "Note: No NVIDIA GPU driver detected on this machine; switch Device to 'cpu' if CUDA is unavailable."
        self.compute_warning_label.setText(msg)
        self.compute_warning_label.setVisible(bool(msg))
        self._refresh_cache_ui_state()

    def _on_backbone_changed(self, _index=None):
        if self._closing or not hasattr(self, "backbone_combobox"):
            return
        self.selected_backbone = str(self.backbone_combobox.currentData() or "")
        self.settings.setValue("selected_backbone", self.selected_backbone)
        self._refresh_base_model_status()
        self._update_compute_warning()
        self._update_model_option_states()
        self._validate_file_paths()
        self._refresh_cache_ui_state()

    def _refresh_base_model_status(self, *_args):
        """Show fast disk-only local cache status and precision hints for the effective base model."""
        if self._closing or not hasattr(self, "base_model_status_label"):
            return
        bb = self._resolve_effective_backbone()
        spec = BASE_MODEL_SPECS.get(bb, BASE_MODEL_SPECS["esm3_sm_open_v0"])
        base_repo = self.base_repo_path_edit.text().strip() if hasattr(self, "base_repo_path_edit") else self.base_repo_path
        raw_loc = self.base_model_loc_edit.text().strip() if hasattr(self, "base_model_loc_edit") else ""
        resolved_loc = resolve_user_path(raw_loc, base_repo) if raw_loc else ""
        is_cached, cached_path = detect_local_base_model_cache(bb, resolved_loc)

        dtype_txt = self.model_dtype_combobox.currentText() if hasattr(self, "model_dtype_combobox") else "float32"
        bf16_note = ""
        if spec.get("bf16_recommended") and dtype_txt == "float32":
            bf16_note = " | Tip: bfloat16 recommended (~12 GB VRAM vs ~25 GB fp32)"

        if is_cached:
            self.base_model_status_label.setText(
                f"✓ {spec['short_name']} cached locally ({spec['repo_id']}){bf16_note}"
            )
            self.base_model_status_label.setToolTip(f"Cached weights found at: {cached_path}")
            self.base_model_status_label.setStyleSheet(
                "color: #9a6700; font-size: 11px;" if bf16_note else "color: #1b7a3d; font-size: 11px;"
            )
        else:
            self.base_model_status_label.setText(
                f"{spec['short_name']} ({spec['approx_size']}) not cached — click Download or auto-downloads on Run{bf16_note}"
            )
            self.base_model_status_label.setToolTip(f"HuggingFace repo: {spec['repo_id']}")
            self.base_model_status_label.setStyleSheet(
                "color: #9a6700; font-size: 11px;" if bf16_note else "color: #555555; font-size: 11px;"
            )

    def _toggle_advanced_options(self, checked):
        self.advanced_options_frame.setVisible(checked)
        self.toggle_advanced_button.setText("▾ Advanced Model Options" if checked else "▸ Advanced Model Options")

    def _sync_default_lora_alphas(self, _text=None):
        """Sync Advanced WT/MT LoRA alpha spinboxes to the active config/checkpoint defaults when not overridden."""
        if self._closing or not hasattr(self, "lora_alpha_wt_spinbox"):
            return
        if self.zero_shot_checkbox.isChecked() or self.per_head_alpha_checkbox.isChecked():
            return
        base_repo = self.base_repo_path_edit.text().strip() if hasattr(self, "base_repo_path_edit") else self.base_repo_path
        ckpt_raw = self.checkpoint_path_edit.text().strip() if hasattr(self, "checkpoint_path_edit") else ""
        cfg_raw = self.config_file_edit.text().strip() if hasattr(self, "config_file_edit") else ""
        is_hf_ckpt = ckpt_raw.lower().startswith("hf://")
        ckpt = "" if is_hf_ckpt else (resolve_user_path(ckpt_raw, base_repo) if ckpt_raw else "")
        cfg = resolve_user_path(cfg_raw, base_repo) if cfg_raw else ""
        alpha_wt, alpha_mt = read_hparams_lora_alphas(config_path=cfg, checkpoint_path=ckpt)
        self.lora_alpha_wt_spinbox.blockSignals(True)
        self.lora_alpha_mt_spinbox.blockSignals(True)
        self.lora_alpha_wt_spinbox.setValue(alpha_wt)
        self.lora_alpha_mt_spinbox.setValue(alpha_mt)
        self.lora_alpha_wt_spinbox.blockSignals(False)
        self.lora_alpha_mt_spinbox.blockSignals(False)

    def _on_zero_shot_toggled(self, checked):
        """Apply and lock standard zero-shot ESM3-small-open settings, or restore defaults on uncheck."""
        if self._closing:
            return
        widgets = (
            self.sigma_spinbox,
            self.mask_strategy_combobox,
            self.plddt_mode_combobox,
            self.enable_calibration_checkbox,
            self.per_head_mask_checkbox,
            self.wt_mask_combobox,
            self.mt_mask_combobox,
            self.per_head_alpha_checkbox,
            self.lora_alpha_wt_spinbox,
            self.lora_alpha_mt_spinbox,
            self.manual_cal_checkbox,
            self.cal_scale_wt_spinbox,
            self.cal_bias_wt_spinbox,
            self.cal_scale_mt_spinbox,
            self.cal_bias_mt_spinbox,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            if checked:
                self.sigma_spinbox.setValue(0.0)
                idx_indep = self.mask_strategy_combobox.findData("independent")
                if idx_indep >= 0:
                    self.mask_strategy_combobox.setCurrentIndex(idx_indep)
                idx_one = self.plddt_mode_combobox.findData("one")
                if idx_one >= 0:
                    self.plddt_mode_combobox.setCurrentIndex(idx_one)
                self.enable_calibration_checkbox.setChecked(False)
                self.per_head_mask_checkbox.setChecked(False)
                self.wt_mask_combobox.setCurrentIndex(0)
                self.mt_mask_combobox.setCurrentIndex(0)
                self.per_head_alpha_checkbox.setChecked(False)
                self.lora_alpha_wt_spinbox.setValue(0.0)
                self.lora_alpha_mt_spinbox.setValue(0.0)
                self.manual_cal_checkbox.setChecked(False)
            else:
                self.sigma_spinbox.setValue(1.0)
                self.mask_strategy_combobox.setCurrentIndex(0)  # Checkpoint default
                self.plddt_mode_combobox.setCurrentIndex(0)     # Checkpoint default
                self.enable_calibration_checkbox.setChecked(True)
                self.per_head_mask_checkbox.setChecked(False)
                self.wt_mask_combobox.setCurrentIndex(0)
                self.mt_mask_combobox.setCurrentIndex(0)
                self.per_head_alpha_checkbox.setChecked(False)
                self.manual_cal_checkbox.setChecked(False)
                self.cal_scale_wt_spinbox.setValue(1.0)
                self.cal_bias_wt_spinbox.setValue(0.0)
                self.cal_scale_mt_spinbox.setValue(1.0)
                self.cal_bias_mt_spinbox.setValue(0.0)
        finally:
            for w in widgets:
                w.blockSignals(False)

        if not checked:
            self._sync_default_lora_alphas()
        self._refresh_base_model_status()
        self._update_model_option_states()
        self._validate_file_paths()

    def _update_model_option_states(self, _checked=None):
        """Enable/disable main and Advanced model controls based on Zero-shot, backbone, and per-section toggles."""
        if self._closing or not hasattr(self, "zero_shot_checkbox"):
            return
        is_zs = self.zero_shot_checkbox.isChecked()
        eff_bb = self._resolve_effective_backbone()
        is_esmc = is_esmc_backbone_name(eff_bb)
        per_mask = (not is_zs) and self.per_head_mask_checkbox.isChecked()
        per_alpha = (not is_zs) and self.per_head_alpha_checkbox.isChecked()
        cal_on = (not is_zs) and self.enable_calibration_checkbox.isChecked()
        if not cal_on and self.manual_cal_checkbox.isChecked():
            self.manual_cal_checkbox.blockSignals(True)
            self.manual_cal_checkbox.setChecked(False)
            self.manual_cal_checkbox.blockSignals(False)
        manual_cal = cal_on and self.manual_cal_checkbox.isChecked()

        # Checkpoint / LoRA Config files are not used in Zero-shot preset (Base Model stays enabled!)
        self.checkpoint_path_edit.setEnabled(not is_zs)
        self.checkpoint_browse_btn.setEnabled(not is_zs)
        if hasattr(self, "download_hf_lora_button"):
            self.download_hf_lora_button.setEnabled(not is_zs)
        self.config_file_edit.setEnabled(not is_zs)
        self.config_browse_btn.setEnabled(not is_zs)

        # Main controls
        self.mask_strategy_combobox.setEnabled((not is_zs) and (not per_mask))
        self.sigma_spinbox.setEnabled((not is_zs) and (not per_alpha))

        # Advanced controls (pLDDT only applies to ESM3, not sequence-only ESMC)
        self.plddt_mode_combobox.setEnabled((not is_zs) and (not is_esmc))
        self.enable_calibration_checkbox.setEnabled(not is_zs)
        self.per_head_mask_checkbox.setEnabled(not is_zs)
        self.wt_mask_combobox.setEnabled(per_mask)
        self.mt_mask_combobox.setEnabled(per_mask)
        self.per_head_alpha_checkbox.setEnabled(not is_zs)
        self.lora_alpha_wt_spinbox.setEnabled(per_alpha)
        self.lora_alpha_mt_spinbox.setEnabled(per_alpha)
        self.manual_cal_checkbox.setEnabled(cal_on)
        self.cal_scale_wt_spinbox.setEnabled(manual_cal)
        self.cal_bias_wt_spinbox.setEnabled(manual_cal)
        self.cal_scale_mt_spinbox.setEnabled(manual_cal)
        self.cal_bias_mt_spinbox.setEnabled(manual_cal)

        self._update_sigma_zero_warning()

    def _update_sigma_zero_warning(self, *_args):
        """Warn inline whenever the user manually sets sigma = 0 (or zero LoRA alpha) without Zero-shot checked."""
        if self._closing or not hasattr(self, "sigma_zero_warning_label"):
            return
        if self.zero_shot_checkbox.isChecked():
            self.sigma_zero_warning_label.setText("")
            self.sigma_zero_warning_label.setVisible(False)
            return

        per_alpha = self.per_head_alpha_checkbox.isChecked()
        if per_alpha:
            wt_zero = (self.lora_alpha_wt_spinbox.value() == 0.0)
            mt_zero = (self.lora_alpha_mt_spinbox.value() == 0.0)
            both_zero = wt_zero and mt_zero
            any_zero = wt_zero or mt_zero
        else:
            both_zero = (self.sigma_spinbox.value() == 0.0)
            wt_zero = mt_zero = any_zero = both_zero

        if not any_zero:
            self.sigma_zero_warning_label.setText("")
            self.sigma_zero_warning_label.setVisible(False)
            return

        if not both_zero:
            zero_head = "WT" if wt_zero else "MT"
            other_head = "MT" if wt_zero else "WT"
            self.sigma_zero_warning_label.setText(
                f"Note: {zero_head} LoRA α = 0 zeroes the {zero_head} adapter while {other_head} LoRA α remains active."
            )
            self.sigma_zero_warning_label.setVisible(True)
            return

        is_esmc = is_esmc_backbone_name(self._resolve_effective_backbone())
        caveats = []
        if self.enable_calibration_checkbox.isChecked():
            caveats.append("calibration heads remain active")
        plddt_val = self.plddt_mode_combobox.currentData() or ""
        if not is_esmc and plddt_val != "one":
            caveats.append(f"pLDDT mode is '{self.plddt_mode_combobox.currentText()}'")
        if self.per_head_mask_checkbox.isChecked():
            wt_m = self.wt_mask_combobox.currentData() or "Checkpoint default"
            mt_m = self.mt_mask_combobox.currentData() or "Checkpoint default"
            if wt_m != "independent" or mt_m != "independent":
                caveats.append(f"masking is WT={wt_m}, MT={mt_m}")
        else:
            ms = self.mask_strategy_combobox.currentData() or ""
            if ms != "independent":
                caveats.append(f"mask strategy is '{self.mask_strategy_combobox.currentText()}'")

        trigger = "WT α = 0, MT α = 0" if per_alpha else "σ = 0"
        if caveats:
            self.sigma_zero_warning_label.setText(
                f"Warning: {trigger} zeroes LoRA adapters, but {'; '.join(caveats)}. "
                "Check 'Zero-shot (pretrained base model)' above for standard zero-shot, or adjust Advanced Model Options."
            )
        else:
            self.sigma_zero_warning_label.setText(
                f"Note: {trigger} zeroes LoRA adapters manually ('Zero-shot' preset is unchecked; "
                "selected checkpoint/config metadata still applies)."
            )
        self.sigma_zero_warning_label.setVisible(True)

    def _validate_file_paths(self):
        if self._closing or not hasattr(self, "file_warning_label"):
            return
        if hasattr(self, "zero_shot_checkbox") and self.zero_shot_checkbox.isChecked():
            self.file_warning_label.setText("")
            self.file_warning_label.setVisible(False)
            return
        warnings = []
        base_repo = self.base_repo_path_edit.text().strip() if hasattr(self, "base_repo_path_edit") else self.base_repo_path
        ckpt_raw = self.checkpoint_path_edit.text().strip()
        cfg_raw = self.config_file_edit.text().strip()
        is_hf_ckpt = ckpt_raw.lower().startswith("hf://")

        ckpt = ckpt_raw if is_hf_ckpt else (resolve_user_path(ckpt_raw, base_repo) if ckpt_raw else "")
        cfg = resolve_user_path(cfg_raw, base_repo) if cfg_raw else ""

        if ckpt and not is_hf_ckpt and not os.path.exists(ckpt):
            warnings.append("Checkpoint file does not exist.")
        if cfg and not os.path.exists(cfg):
            warnings.append("Config file does not exist.")
        if not ckpt and not cfg:
            warnings.append("No checkpoint or LoRA config set (check 'Zero-shot' for pretrained scoring, or provide a checkpoint/config).")

        explicit_bb = str(self.backbone_combobox.currentData() or "").strip() if hasattr(self, "backbone_combobox") else ""
        if explicit_bb and ((ckpt and not is_hf_ckpt and os.path.isfile(ckpt)) or (cfg and os.path.isfile(cfg))):
            ckpt_bb = read_hparams_backbone(
                config_path=cfg,
                checkpoint_path="" if is_hf_ckpt else ckpt,
                default="esm3_sm_open_v0",
            )
            if ckpt_bb != explicit_bb:
                bb_short = BASE_MODEL_SPECS.get(explicit_bb, {}).get("short_name", explicit_bb)
                ck_short = BASE_MODEL_SPECS.get(ckpt_bb, {}).get("short_name", ckpt_bb)
                warnings.append(
                    f"Checkpoint targets {ck_short}, not {bb_short}. Check 'Zero-shot' to run pretrained {bb_short}, "
                    f"choose a {bb_short} checkpoint, or set Base Model to 'Auto (from checkpoint)'."
                )

        if warnings:
            self.file_warning_label.setText("WARNING: " + " | ".join(warnings))
            self.file_warning_label.setVisible(True)
        else:
            self.file_warning_label.setText("")
            self.file_warning_label.setVisible(False)

    def _refresh_load_last_output_button(self):
        if not hasattr(self, "load_last_output_button"):
            return
        candidate = self._get_last_output_candidate()
        self.load_last_output_button.setEnabled(bool(candidate))

    def _refresh_export_buttons(self):
        if not hasattr(self, "export_heatmap_button"):
            return
        has_singles = bool(self.last_parsed_csv and self.last_parsed_csv.all_singles_scores)
        has_multis = bool(
            self.current_ranked_pairs
            or (self.last_parsed_csv and (self.last_parsed_csv.multi_records or self.last_parsed_csv.double_records))
        )
        self.export_heatmap_button.setEnabled(has_singles)
        self.export_pair_card_button.setEnabled(has_multis)
        self.show_all_pairs_button.setEnabled(bool(self.current_ranked_pairs))

    def _get_last_output_candidate(self):
        if self.predicted_output_path and os.path.isfile(self.predicted_output_path):
            return self.predicted_output_path
        if hasattr(self, "script_output_csv_path_edit"):
            raw = self.script_output_csv_path_edit.text().strip()
            if raw:
                base_repo = self.base_repo_path_edit.text().strip() if hasattr(self, "base_repo_path_edit") else self.base_repo_path
                resolved = resolve_user_path(raw, base_repo)
                if os.path.isfile(resolved):
                    return resolved
        return ""

    def _update_scope_ui(self):
        is_full = self.radio_full.isChecked()
        is_fast = self.radio_fast_doubles.isChecked()
        self.mode_combobox.setEnabled(is_full)
        self.selected_residues_edit.setEnabled(is_full or is_fast)
        self.grab_sel_button.setEnabled(is_full or is_fast)
        self.screen_except_checkbox.setEnabled(is_full or is_fast)

        current_mode = self.mode_combobox.currentText()
        is_doubles_mode = (current_mode == "singles+doubles")
        should_enable_dist = is_full and is_doubles_mode

        self.enable_distance_checkbox.setEnabled(should_enable_dist)
        if not should_enable_dist:
            self.enable_distance_checkbox.setChecked(False)
            self.distance_threshold_spinbox.setEnabled(False)
        else:
            self.distance_threshold_spinbox.setEnabled(self.enable_distance_checkbox.isChecked())

        is_explicit = self.radio_explicit.isChecked()
        self.mutations_edit.setEnabled(is_explicit)

        if hasattr(self, "fast_order_combobox"):
            self.fast_order_combobox.setEnabled(is_fast)
        self.fast_top_n_spinbox.setEnabled(is_fast)
        self.fast_top_m_spinbox.setEnabled(is_fast)
        self.fast_filter_cys_pro_checkbox.setEnabled(is_fast)
        self.fast_enable_dist_checkbox.setEnabled(is_fast)
        self.fast_dist_spinbox.setEnabled(is_fast and self.fast_enable_dist_checkbox.isChecked())

        is_comb = hasattr(self, "radio_combinatorial") and self.radio_combinatorial.isChecked()
        is_comb_mcmc = is_comb and (self.comb_strategy_combobox.currentData() == "mcmc")
        if hasattr(self, "comb_positions_edit"):
            self.comb_positions_edit.setEnabled(is_comb)
            self.comb_grab_sel_button.setEnabled(is_comb)
            self.comb_strategy_combobox.setEnabled(is_comb)
            self.comb_max_muts_spinbox.setEnabled(is_comb)
            self.comb_exclude_mut_cp_checkbox.setEnabled(is_comb)
            self.comb_mcmc_widget.setVisible(is_comb_mcmc)
            self.comb_temp_spinbox.setEnabled(is_comb_mcmc)
            self.comb_steps_spinbox.setEnabled(is_comb_mcmc)
            self.comb_chains_spinbox.setEnabled(is_comb_mcmc)
            self.comb_seed_label.setVisible(is_comb_mcmc)
            self.comb_seed_spinbox.setVisible(is_comb_mcmc)
            self.comb_seed_spinbox.setEnabled(is_comb_mcmc)
            self._update_combinatorial_status()

        if hasattr(self, "inference_view_combobox"):
            self.inference_view_combobox.setEnabled(not is_fast)
        self._update_backbone_muts_status()

    def _update_combinatorial_status(self):
        """Refresh the live combinatorial library size estimate and >4-position exponential warning."""
        if not hasattr(self, "comb_warning_label"):
            return
        is_comb = hasattr(self, "radio_combinatorial") and self.radio_combinatorial.isChecked()
        if not is_comb:
            self.comb_warning_label.setVisible(False)
            return

        valid_pos, invalid_toks = parse_combinatorial_positions(self.comb_positions_edit.text())
        if invalid_toks:
            self.comb_warning_label.setStyleSheet(
                "QLabel { background: #fdecec; border: 1px solid #d9534f; color: #8b1a1a; "
                "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
            )
            self.comb_warning_label.setText(
                f"Invalid position(s): {', '.join(invalid_toks[:5])}. Use comma-separated PDB indices (e.g. 12,15,28 or -2,15A)."
            )
            self.comb_warning_label.setVisible(True)
            return

        n_pos = len(valid_pos)
        if n_pos < 2:
            self.comb_warning_label.setStyleSheet(
                "QLabel { color: #555555; padding: 2px 4px 2px 20px; font-size: 11px; }"
            )
            self.comb_warning_label.setText(
                "Specify at least 2 residue positions (e.g. 12,15,28) or click 'Grab Selection'."
            )
            self.comb_warning_label.setVisible(True)
            return

        strategy = self.comb_strategy_combobox.currentData() or "deterministic"
        raw_max_m = int(self.comb_max_muts_spinbox.value())
        eff_max_m = n_pos if raw_max_m <= 0 else min(raw_max_m, n_pos)
        excl_cp = self.comb_exclude_mut_cp_checkbox.isChecked()
        per_site_n = 17 if excl_cp else 19
        mut_counts = [per_site_n] * n_pos
        space_n = combinatorial_space_size(n_pos, eff_max_m, mut_counts)
        full_n = combinatorial_space_size(n_pos, n_pos, mut_counts)
        cp_note = " (est., excl. Mut C/P)" if excl_cp else ""

        if n_pos > 4:
            self.comb_warning_label.setStyleSheet(
                "QLabel { background: #fff4e5; border: 1px solid #d9822b; color: #7a3e00; "
                "padding: 5px 7px; border-radius: 3px; font-size: 11px; }"
            )
            if strategy == "deterministic":
                if eff_max_m < n_pos:
                    self.comb_warning_label.setText(
                        f"⚠ Exponential cost warning: {n_pos} positions (>4; full space {full_n:,}{cp_note} grows as ~20^k). "
                        f"With Max Muts = {eff_max_m}, Deterministic evaluates {space_n:,} variants."
                    )
                else:
                    self.comb_warning_label.setText(
                        f"⚠ Exponential cost warning: {n_pos} positions (>4) span {space_n:,} variants{cp_note} (~20^k). "
                        f"Lower 'Max Muts' or switch to Heuristic (MCMC) to avoid prohibitive runtime."
                    )
            else:
                steps = int(self.comb_steps_spinbox.value())
                chains = int(self.comb_chains_spinbox.value())
                temp = float(self.comb_temp_spinbox.value())
                budget = steps * chains
                self.comb_warning_label.setText(
                    f"⚠ Exponential space warning: {n_pos} positions (>4; full space {full_n:,}{cp_note}, ~20^k). "
                    f"Heuristic (MCMC, T={temp:.2f}) bounds sampling to ≤{budget:,} evaluations ({chains} chains × {steps} steps)."
                )
        else:
            self.comb_warning_label.setStyleSheet(
                "QLabel { color: #2b547e; padding: 2px 4px 2px 20px; font-size: 11px; }"
            )
            if strategy == "deterministic":
                self.comb_warning_label.setText(
                    f"{n_pos} positions, max {eff_max_m} muts → {space_n:,} non-WT variants{cp_note} (Deterministic)."
                )
            else:
                steps = int(self.comb_steps_spinbox.value())
                chains = int(self.comb_chains_spinbox.value())
                temp = float(self.comb_temp_spinbox.value())
                budget = steps * chains
                self.comb_warning_label.setText(
                    f"{n_pos} positions ({space_n:,}-variant space{cp_note}, max {eff_max_m} muts) → "
                    f"MCMC (T={temp:.2f}): {chains} chains × {steps} steps (≤{budget:,} evals)."
                )
        self.comb_warning_label.setVisible(True)

    def _get_backbone_muts_spec(self):
        """Return ``(tokens, errors, canon_pdb_str, ref_mode)`` from the Target Selection Backbone Muts controls."""
        raw = self.backbone_muts_edit.text().strip() if hasattr(self, "backbone_muts_edit") else ""
        ref_mode = (
            str(self.backbone_ref_combobox.currentData() or "background").strip().lower()
            if hasattr(self, "backbone_ref_combobox")
            else "background"
        )
        if ref_mode not in ("background", "wt"):
            ref_mode = "background"
        if not raw:
            return [], [], "", ref_mode
        tokens, errors = parse_backbone_mutations(raw)
        canon = format_backbone_mutations(tokens) if (tokens and not errors) else ""
        return tokens, errors, canon, ref_mode

    def _has_active_wt_compound_backbone(self) -> bool:
        """Return True when valid Backbone Muts are entered with Reference set to Original WT (B+M)."""
        tokens, errors, _canon, ref_mode = self._get_backbone_muts_spec()
        return bool(tokens and not errors and ref_mode == "wt")

    def _check_backbone_muts_against_open_model(self, tokens, model_obj=None, chain_id: str = ""):
        """Return list of mismatch/missing-position error strings against an open ChimeraX structure (empty if OK or no atoms)."""
        if not tokens:
            return []
        if model_obj is None:
            model_id = self.pred_model_combobox.currentData() if hasattr(self, "pred_model_combobox") else None
            if not model_id:
                return []
            models = self.session.models.list(type=Structure)
            model_obj = next((m for m in models if m.id_string == model_id), None)
        if model_obj is None:
            return []
        eff_chain = (chain_id or (self.pred_chain_id_combobox.currentText().strip() if hasattr(self, "pred_chain_id_combobox") else "")).strip()
        if not eff_chain:
            return []
        model_residues = getattr(model_obj, "residues", None)
        if model_residues is None or len(model_residues) == 0:
            return []
        chain_res_map = {}
        has_any_atoms = False
        for r in model_residues:
            atoms = getattr(r, "atoms", ())
            if len(atoms) > 0:
                has_any_atoms = True
            if getattr(r, "chain_id", None) == eff_chain and any(getattr(a, "name", "") == "CA" for a in atoms):
                pk = (int(r.number), normalize_icode(getattr(r, "insertion_code", "")))
                chain_res_map[pk] = str(getattr(r, "name", "") or "").strip().upper()
        if not has_any_atoms or not chain_res_map:
            return []
        errs = []
        for tok in tokens:
            pk = tok["pos_key"]
            pos_s = tok["pos_str"]
            if pk not in chain_res_map:
                errs.append(f"Position {pos_s} (from {tok['mut_str']}) was not found on chain '{eff_chain}'.")
                continue
            res3 = chain_res_map[pk]
            aa1 = _AA3_TO_1.get(res3)
            if aa1 is not None and aa1 != tok["wt"]:
                errs.append(
                    f"WT mismatch for {tok['mut_str']} on chain '{eff_chain}': expected '{tok['wt']}' at {pos_s}, structure has '{aa1}' ({res3})."
                )
        return errs

    def _find_backbone_scope_overlaps(self, tokens):
        """Return overlapping PDB position labels for Direct Mutations (Mode 2) or Combinatorial Screen (Mode 4)."""
        if not tokens:
            return []
        bb_pos_set = {t["pos_key"] for t in tokens}
        bb_pos_str = {t["pos_key"]: t["pos_str"] for t in tokens}
        overlaps = []
        seen = set()
        if hasattr(self, "radio_explicit") and self.radio_explicit.isChecked():
            raw_muts = self.mutations_edit.text().strip()
            for part in raw_muts.split(","):
                for m_tok in parse_mut_string(part.strip()):
                    pk = m_tok["pos_key"]
                    if pk in bb_pos_set and pk not in seen:
                        seen.add(pk)
                        overlaps.append(bb_pos_str[pk])
        elif hasattr(self, "radio_combinatorial") and self.radio_combinatorial.isChecked():
            valid_pos, _inv = parse_combinatorial_positions(self.comb_positions_edit.text())
            bb_str_set = {t["pos_str"] for t in tokens}
            for p_str in valid_pos:
                if p_str in bb_str_set and p_str not in seen:
                    seen.add(p_str)
                    overlaps.append(p_str)
        return overlaps

    def _update_backbone_muts_status(self, *_args):
        """Refresh the live validation/info banner below Target Selection's Backbone Muts row."""
        if self._closing or not hasattr(self, "backbone_muts_status_label"):
            return
        raw = self.backbone_muts_edit.text().strip() if hasattr(self, "backbone_muts_edit") else ""
        if not raw:
            self.backbone_muts_status_label.setText("")
            self.backbone_muts_status_label.setVisible(False)
            return

        tokens, errors, canon, ref_mode = self._get_backbone_muts_spec()
        if errors:
            self.backbone_muts_status_label.setStyleSheet(
                "QLabel { background: #fdecec; border: 1px solid #d9534f; color: #8b1a1a; "
                "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
            )
            self.backbone_muts_status_label.setText("Invalid Backbone Muts: " + "; ".join(errors[:2]))
            self.backbone_muts_status_label.setVisible(True)
            return

        model_errs = self._check_backbone_muts_against_open_model(tokens)
        if model_errs:
            self.backbone_muts_status_label.setStyleSheet(
                "QLabel { background: #fdecec; border: 1px solid #d9534f; color: #8b1a1a; "
                "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
            )
            self.backbone_muts_status_label.setText(model_errs[0])
            self.backbone_muts_status_label.setVisible(True)
            return

        overlaps = self._find_backbone_scope_overlaps(tokens)
        if overlaps:
            mode_lbl = "Direct Mutations" if self.radio_explicit.isChecked() else "Combinatorial Positions"
            self.backbone_muts_status_label.setStyleSheet(
                "QLabel { background: #fdecec; border: 1px solid #d9534f; color: #8b1a1a; "
                "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
            )
            self.backbone_muts_status_label.setText(
                f"Overlap error: {mode_lbl} target locked backbone position(s) {', '.join(overlaps)} ({canon})."
            )
            self.backbone_muts_status_label.setVisible(True)
            return

        n_bb = len(tokens)
        mut_word = "mut" if n_bb == 1 else "muts"
        is_fast = hasattr(self, "radio_fast_doubles") and self.radio_fast_doubles.isChecked()
        if ref_mode == "wt":
            if (not is_fast) and self._should_skip_reverse():
                self.backbone_muts_status_label.setStyleSheet(
                    "QLabel { background: #fff4e5; border: 1px solid #d9822b; color: #7a3e00; "
                    "padding: 4px 6px; border-radius: 3px; font-size: 11px; }"
                )
                self.backbone_muts_status_label.setText(
                    f"⚠ Original WT (B+M) with 'Force WT-view only' is strictly additive and cannot capture interactions "
                    f"with {canon}. Switch Inference View to Auto/Dual-view, or use 'Mutated bg (ΔΔG | B)'."
                )
            else:
                self.backbone_muts_status_label.setStyleSheet(
                    "QLabel { color: #2b547e; padding: 1px 2px; font-size: 11px; }"
                )
                extra_hint = (
                    " (Dual-view WT+MT; filter Positions on large proteins)"
                    if (self.radio_full.isChecked() and self.mode_combobox.currentText() == "singles")
                    else " (Dual-view WT+MT)"
                )
                self.backbone_muts_status_label.setText(
                    f"Fixed WT compound ({n_bb} {mut_word}): {canon} — total ΔΔG(B+M) vs WT{extra_hint}; fixed positions locked."
                )
        else:
            self.backbone_muts_status_label.setStyleSheet(
                "QLabel { color: #2b547e; padding: 1px 2px; font-size: 11px; }"
            )
            self.backbone_muts_status_label.setText(
                f"Fixed background ({n_bb} {mut_word}): {canon} — conditional ΔΔG(M | B) on mutated background (fixed positions locked)."
            )
        self.backbone_muts_status_label.setVisible(True)
        self.backbone_muts_status_label.adjustSize()
        self.backbone_muts_status_label.updateGeometry()
        p_w = self.backbone_muts_status_label.parentWidget()
        if p_w is not None and p_w.layout() is not None:
            p_w.layout().activate()
            p_w.updateGeometry()

    def _should_skip_reverse(self) -> bool:
        """Return True when inference should pass ``--skip_reverse`` (WT-view only).

        Default ('Auto'): WT-view for Full Screen singles screening (1 cached WT forward pass),
        Dual-view (WT+MT) for doubles, Direct Mutations, Combinatorial Screen, and Original-WT
        compound backbone screens (where WT-view is strictly additive and blind to interactions with B).
        Can be overridden in Advanced Model Options ('Force WT-view only' / 'Force Dual-view').
        """
        override = str(self.inference_view_combobox.currentData() or "").strip() if hasattr(self, "inference_view_combobox") else ""
        if override == "wt_only":
            return True
        if override == "dual_view":
            return False
        if self._has_active_wt_compound_backbone():
            return False
        return bool(self.radio_full.isChecked() and self.mode_combobox.currentText() == "singles")

    def _toggle_distance_spinbox(self, checked):
        self.distance_threshold_spinbox.setEnabled(checked)

    def _toggle_fast_dist_spinbox(self, checked):
        self.fast_dist_spinbox.setEnabled(checked and self.radio_fast_doubles.isChecked())

    def _on_transp_changed(self, val):
        self.hide_non_target_chains_checkbox.blockSignals(True)
        self.hide_non_target_chains_checkbox.setChecked(val == 100)
        self.hide_non_target_chains_checkbox.blockSignals(False)

    def _on_hide_fully_toggled(self, checked):
        self.non_target_alpha_spinbox.blockSignals(True)
        if checked:
            self.non_target_alpha_spinbox.setValue(100)
        elif self.non_target_alpha_spinbox.value() >= 99:
            self.non_target_alpha_spinbox.setValue(90)
        self.non_target_alpha_spinbox.blockSignals(False)

    def _on_wt_transp_changed(self, val):
        self.wt_hide_checkbox.blockSignals(True)
        self.wt_hide_checkbox.setChecked(val == 100)
        self.wt_hide_checkbox.blockSignals(False)

    def _on_wt_hide_toggled(self, checked):
        self.wt_stick_alpha_spinbox.blockSignals(True)
        if checked:
            self.wt_stick_alpha_spinbox.setValue(100)
        elif self.wt_stick_alpha_spinbox.value() >= 99:
            self.wt_stick_alpha_spinbox.setValue(50)
        self.wt_stick_alpha_spinbox.blockSignals(False)

    def _on_mut_transp_changed(self, val):
        self.mut_hide_checkbox.blockSignals(True)
        self.mut_hide_checkbox.setChecked(val == 100)
        self.mut_hide_checkbox.blockSignals(False)

    def _on_mut_hide_toggled(self, checked):
        self.mut_stick_alpha_spinbox.blockSignals(True)
        if checked:
            self.mut_stick_alpha_spinbox.setValue(100)
        elif self.mut_stick_alpha_spinbox.value() >= 99:
            self.mut_stick_alpha_spinbox.setValue(0)
        self.mut_stick_alpha_spinbox.blockSignals(False)

    def _on_nearby_transp_changed(self, _val):
        all_hidden = (
            self.nearby_atom_alpha_spinbox.value() == 100
            and self.nearby_res_alpha_spinbox.value() == 100
        )
        self.nearby_hide_checkbox.blockSignals(True)
        self.nearby_hide_checkbox.setChecked(all_hidden)
        self.nearby_hide_checkbox.blockSignals(False)

    def _on_nearby_hide_toggled(self, checked):
        self.nearby_atom_alpha_spinbox.blockSignals(True)
        self.nearby_res_alpha_spinbox.blockSignals(True)
        if checked:
            self.nearby_atom_alpha_spinbox.setValue(100)
            self.nearby_res_alpha_spinbox.setValue(100)
        else:
            if self.nearby_atom_alpha_spinbox.value() >= 99:
                self.nearby_atom_alpha_spinbox.setValue(0)
            if self.nearby_res_alpha_spinbox.value() >= 99:
                self.nearby_res_alpha_spinbox.setValue(80)
        self.nearby_atom_alpha_spinbox.blockSignals(False)
        self.nearby_res_alpha_spinbox.blockSignals(False)

    def _on_show_nearby_toggled(self, checked):
        self.nearby_distance_spinbox.setEnabled(checked)
        self.exclude_nearby_backbone_checkbox.setEnabled(checked)
        self.nearby_atom_color_edit.setEnabled(checked)
        self.nearby_atom_color_btn.setEnabled(checked)
        self.nearby_atom_style_combo.setEnabled(checked)
        self.nearby_atom_alpha_spinbox.setEnabled(checked)
        self.nearby_res_color_edit.setEnabled(checked)
        self.nearby_res_color_btn.setEnabled(checked)
        self.nearby_res_style_combo.setEnabled(checked)
        self.nearby_res_alpha_spinbox.setEnabled(checked)
        self.nearby_hide_checkbox.setEnabled(checked)

    # ---------------- UI Callbacks -----------------
    def _grab_selection(self):
        self._grab_selection_into(self.selected_residues_edit)

    def _grab_comb_selection(self):
        self._grab_selection_into(self.comb_positions_edit)

    def _grab_selection_into(self, target_edit):
        try:
            atoms = selected_atoms(self.session)
            if atoms is None or len(atoms) == 0:
                target_edit.setText("")
                self._set_status("No residues selected.", level="warning")
                return

            target_model_id = self.pred_model_combobox.currentData()
            target_chain = self.pred_chain_id_combobox.currentText().strip()
            pt_amino = getattr(Residue, "PT_AMINO", 1)

            # Deduplicate selected residues (atoms.residues has one entry per atom in ChimeraX!)
            unique_res = getattr(atoms, "unique_residues", None)
            if unique_res is None:
                seen_ids = set()
                unique_res = []
                for res in atoms.residues:
                    rid = id(res)
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        unique_res.append(res)

            # For multi-model NMR ensembles (e.g. target '#1.1' with siblings '#1.2'.. '#1.20' stacked in 3D),
            # rubberband drag / click selection often hits sibling conformers. Accept sibling conformers
            # from the same parent NMR ensemble when their (number, icode) exists on the target model & chain.
            nmr_parent_prefix = None
            target_valid_pos = None
            if target_model_id and "." in str(target_model_id):
                nmr_parent_prefix = str(target_model_id).split(".")[0] + "."
                target_struct = next(
                    (m for m in self.session.models.list(type=Structure) if m.id_string == target_model_id),
                    None,
                )
                if target_struct is not None:
                    target_valid_pos = {
                        (r.number, normalize_icode(getattr(r, "insertion_code", "")))
                        for r in target_struct.residues
                        if (not target_chain or r.chain_id == target_chain)
                        and getattr(r, "polymer_type", pt_amino) == pt_amino
                    }

            pos_keys = set()
            other_count = 0
            non_protein_count = 0
            matched_via_nmr_sibling = False
            for res in unique_res:
                struct_id = getattr(getattr(res, "structure", None), "id_string", None)
                is_exact_model = (not target_model_id or not struct_id or struct_id == target_model_id)
                is_nmr_sibling = (
                    not is_exact_model
                    and nmr_parent_prefix is not None
                    and struct_id is not None
                    and struct_id.startswith(nmr_parent_prefix)
                )
                if not is_exact_model and not is_nmr_sibling:
                    other_count += 1
                    continue
                if target_chain and res.chain_id != target_chain:
                    other_count += 1
                    continue
                if getattr(res, "polymer_type", pt_amino) != pt_amino:
                    non_protein_count += 1
                    continue
                pk = (res.number, normalize_icode(getattr(res, "insertion_code", "")))
                if is_nmr_sibling:
                    if target_valid_pos is not None and pk not in target_valid_pos:
                        other_count += 1
                        continue
                    matched_via_nmr_sibling = True
                pos_keys.add(pk)

            if not pos_keys:
                target_edit.setText("")
                scope_desc = f"model #{target_model_id}" if target_model_id else "target model"
                if target_chain:
                    scope_desc += f" chain {target_chain}"
                extra_bits = []
                if non_protein_count:
                    extra_bits.append(f"{non_protein_count} solvent/ligand residue(s) skipped")
                if other_count:
                    extra_bits.append(f"{other_count} residue(s) selected in other model/chain")
                suffix = f" ({'; '.join(extra_bits)})" if extra_bits else ""
                self._set_status(
                    f"No selected protein residues in {scope_desc}{suffix}.",
                    level="warning",
                )
                return

            ordered = sorted(pos_keys, key=lambda pk: (pk[0], pk[1]))
            formatted = [format_res_pos(pk) for pk in ordered]
            target_edit.setText(",".join(formatted))
            notes = []
            if matched_via_nmr_sibling and nmr_parent_prefix:
                notes.append(f"via NMR ensemble #{nmr_parent_prefix[:-1]}")
            if non_protein_count:
                notes.append(f"ignored {non_protein_count} solvent/ligand")
            if other_count:
                notes.append(f"ignored {other_count} outside target model/chain")
            extra = f" ({'; '.join(notes)})" if notes else ""
            self._set_status(f"Grabbed {len(formatted)} unique residue position(s){extra}.", level="success")
        except Exception as e:
            self.session.logger.warning(f"Could not grab selection: {e}")
            self._set_status("Failed to grab selection.", level="error")

    def _prune_closed_clone_ids(self, removed_models=None):
        """Remove closed ChimeraX models from generated-clone tracking so reused model IDs are never hidden."""
        if removed_models:
            removed_ids = set()
            for rm in removed_models:
                self._generated_clone_models.discard(rm)
                rid = getattr(rm, "id_string", None)
                if rid:
                    removed_ids.add(rid)
                    removed_ids.add(rid.split(".")[0])
            if removed_ids and self.mutated_model_id_strings:
                self.mutated_model_id_strings = [
                    mid for mid in self.mutated_model_id_strings
                    if mid not in removed_ids and mid.split(".")[0] not in removed_ids
                ]

        # Also drop any tracked clone IDs or objects that no longer exist in session.models
        try:
            live_models = list(self.session.models.list())
            live_set = set(live_models)
            self._generated_clone_models = {
                m for m in self._generated_clone_models
                if m in live_set and not getattr(m, "deleted", False)
            }
            if self.mutated_model_id_strings:
                live_ids = set()
                for m in live_models:
                    mid = getattr(m, "id_string", None)
                    if mid:
                        live_ids.add(mid)
                        live_ids.add(mid.split(".")[0])
                self.mutated_model_id_strings = [
                    mid for mid in self.mutated_model_id_strings
                    if mid in live_ids or mid.split(".")[0] in live_ids
                ]
        except Exception:
            pass

    def _is_generated_clone(self, model):
        if model in self._generated_clone_models:
            return True
        if not self.mutated_model_id_strings:
            return False
        mid = model.id_string
        top_id = mid.split(".")[0]
        return mid in self.mutated_model_id_strings or top_id in self.mutated_model_id_strings

    def _refresh_models(self, trigger_name=None, trigger_data=None):
        if self._closing or self._suppress_model_refresh:
            return

        if trigger_name == "remove models":
            self._prune_closed_clone_ids(removed_models=trigger_data)
        else:
            self._prune_closed_clone_ids()

        try:
            current_model_id = self.pred_model_combobox.currentData()

            self.pred_model_combobox.blockSignals(True)
            self.pred_model_combobox.clear()

            models = [
                m for m in self.session.models.list(type=Structure)
                if not self._is_generated_clone(m)
            ]

            for m in models:
                self.pred_model_combobox.addItem(f"#{m.id_string} {m.name}", m.id_string)

            idx = self.pred_model_combobox.findData(current_model_id)
            if idx >= 0:
                self.pred_model_combobox.setCurrentIndex(idx)
            elif self.pred_model_combobox.count() > 0:
                self.pred_model_combobox.setCurrentIndex(0)

            self.pred_model_combobox.blockSignals(False)

            if hasattr(self, "viz_model_combobox"):
                self.viz_model_combobox.blockSignals(True)
                self.viz_model_combobox.clear()
                for i in range(self.pred_model_combobox.count()):
                    self.viz_model_combobox.addItem(
                        self.pred_model_combobox.itemText(i),
                        self.pred_model_combobox.itemData(i),
                    )
                self.viz_model_combobox.setCurrentIndex(self.pred_model_combobox.currentIndex())
                self.viz_model_combobox.blockSignals(False)

            self._on_model_selected()

        except RuntimeError as e:
            if "deleted" in str(e).lower():
                self.session.logger.warning("Model refresh trigger skipped: UI widget already deleted.")
                return
            self.session.logger.error(f"Error refreshing models: {e}")

    def _on_model_selected(self, index=None):
        if self._closing:
            return

        current_chain = self.pred_chain_id_combobox.currentText()
        self.pred_chain_id_combobox.blockSignals(True)
        self.pred_chain_id_combobox.clear()

        model_id = self.pred_model_combobox.currentData()
        if not model_id:
            self.pred_chain_id_combobox.blockSignals(False)
            if hasattr(self, "viz_chain_id_combobox"):
                self.viz_chain_id_combobox.blockSignals(True)
                self.viz_chain_id_combobox.clear()
                self.viz_chain_id_combobox.blockSignals(False)
            return

        models = self.session.models.list(type=Structure)
        target_model = next((m for m in models if m.id_string == model_id), None)

        chains = set()
        if target_model:
            for c in target_model.chains:
                chains.add(c.chain_id)

        if chains:
            self.pred_chain_id_combobox.addItems(sorted(chains))
        else:
            self.pred_chain_id_combobox.addItems(["A"])

        if current_chain in chains:
            self.pred_chain_id_combobox.setCurrentText(current_chain)

        self.pred_chain_id_combobox.blockSignals(False)

        if hasattr(self, "viz_model_combobox"):
            idx = self.pred_model_combobox.currentIndex()
            if self.viz_model_combobox.currentIndex() != idx:
                self.viz_model_combobox.blockSignals(True)
                self.viz_model_combobox.setCurrentIndex(idx)
                self.viz_model_combobox.blockSignals(False)

            self.viz_chain_id_combobox.blockSignals(True)
            self.viz_chain_id_combobox.clear()
            self.viz_chain_id_combobox.addItems(
                [self.pred_chain_id_combobox.itemText(i) for i in range(self.pred_chain_id_combobox.count())]
            )
            self.viz_chain_id_combobox.setCurrentText(self.pred_chain_id_combobox.currentText())
            self.viz_chain_id_combobox.blockSignals(False)
        self._update_backbone_muts_status()

    def _on_viz_model_selected(self, index=None):
        if self._closing:
            return
        idx = self.viz_model_combobox.currentIndex()
        if self.pred_model_combobox.currentIndex() != idx:
            self.pred_model_combobox.blockSignals(True)
            self.pred_model_combobox.setCurrentIndex(idx)
            self.pred_model_combobox.blockSignals(False)
            self._on_model_selected()

    def _on_pred_chain_changed(self, text):
        if self._closing:
            return
        if hasattr(self, "viz_chain_id_combobox") and self.viz_chain_id_combobox.currentText() != text:
            self.viz_chain_id_combobox.blockSignals(True)
            self.viz_chain_id_combobox.setCurrentText(text)
            self.viz_chain_id_combobox.blockSignals(False)
        self._update_backbone_muts_status()

    def _on_viz_chain_changed(self, text):
        if self._closing:
            return
        if self.pred_chain_id_combobox.currentText() != text:
            self.pred_chain_id_combobox.blockSignals(True)
            self.pred_chain_id_combobox.setCurrentText(text)
            self.pred_chain_id_combobox.blockSignals(False)

    def _browse_base_repo(self):
        w = getattr(self.session.ui, "main_window", None)
        folder_path = QFileDialog.getExistingDirectory(w, "Select Base esm-msr Repository Folder", self._current_base_repo())
        if folder_path:
            folder_path = os.path.normpath(folder_path)
            # If a user selects ChimeraX-ESM_MSR/ or src/ instead of the repo root, auto-ascend cleanly.
            if not os.path.isfile(os.path.join(folder_path, "src", "esm_msr", "inference.py")):
                parent_cand = os.path.dirname(folder_path)
                if os.path.isfile(os.path.join(parent_cand, "src", "esm_msr", "inference.py")):
                    self._set_status(
                        f"Detected repository root at parent folder '{parent_cand}' (selected subfolder automatically adjusted).",
                        level="info",
                    )
                    folder_path = os.path.normpath(parent_cand)
            self.base_repo_path = folder_path
            self.base_repo_path_edit.setText(folder_path)
            self.settings.setValue("base_repo_path", folder_path)
            self.session.logger.info(f"Base repository path persistently saved: {folder_path}")
            self._update_paths_from_base_repo(folder_path, is_init=False)

    def _update_paths_from_base_repo(self, base_path, is_init=False):
        if not base_path:
            self.python_script_path = ""
            if not is_init:
                self.checkpoint_path = ""
                self.script_output_csv_path = ""
        else:
            self.python_script_path = os.path.normpath(os.path.join(base_path, "src", "esm_msr", "inference.py"))
            cur_ckpt = self.checkpoint_path_edit.text().strip() if hasattr(self, "checkpoint_path_edit") else self.checkpoint_path
            default_local = os.path.normpath(
                os.path.join(base_path, "LoRA_models", "esm-msr", "lora_seed1.safetensors")
            )
            default_ckpt = default_local if os.path.isfile(default_local) else "hf://sareeves96/esm-msr/lora_seed1.safetensors"
            if (not is_init and not cur_ckpt) or not self.checkpoint_path:
                self.checkpoint_path = default_ckpt
            elif not is_init and cur_ckpt and not cur_ckpt.lower().startswith("hf://") and not os.path.isfile(resolve_user_path(cur_ckpt, base_path)):
                self.checkpoint_path = default_ckpt
            if not is_init or not self.script_output_csv_path:
                self.script_output_csv_path = os.path.normpath(os.path.join(base_path, "example_inference.csv"))

            # Preserve an already-configured valid Python Env (e.g. from Auto-Detect) instead of overwriting it!
            cur_env = self.python_env_edit.text().strip() if hasattr(self, "python_env_edit") else self.python_env
            keep_existing_env = False
            if cur_env:
                prog, _bargs, err = resolve_python_command(cur_env, base_path)
                if prog and not err:
                    keep_existing_env = True
                    self.python_env = cur_env
            if not keep_existing_env:
                local_venv = os.path.normpath(os.path.join(base_path, "msr_venv"))
                if os.path.isdir(local_venv):
                    self.python_env = local_venv
                elif not cur_env:
                    self.python_env = local_venv

        if hasattr(self, "checkpoint_path_edit"):
            self.checkpoint_path_edit.setText(self.checkpoint_path)
        if hasattr(self, "script_output_csv_path_edit"):
            self.script_output_csv_path_edit.setText(self.script_output_csv_path)
        if hasattr(self, "python_env_edit"):
            self.python_env_edit.setText(self.python_env)

    # ---------------- Generic File Browsers -----------------
    def _browse_script_output_csv(self):
        w = getattr(self.session.ui, "main_window", None)
        fp, _ = QFileDialog.getSaveFileName(
            w, "Specify Prediction Output CSV File Path",
            self.script_output_csv_path_edit.text(), "CSV Files (*.csv);;All Files (*)",
        )
        if fp:
            if not fp.lower().endswith(".csv"):
                fp += ".csv"
            norm_fp = os.path.normpath(fp)
            self.script_output_csv_path = norm_fp
            self.script_output_csv_path_edit.setText(norm_fp)
            self.settings.setValue("script_output_csv_path", norm_fp)

    def _browse_checkpoint_path(self):
        w = getattr(self.session.ui, "main_window", None)
        fp, _ = QFileDialog.getOpenFileName(
            w, "Select Checkpoint File",
            self.checkpoint_path_edit.text(), "Checkpoint Files (*.ckpt *.safetensors);;All Files (*)",
        )
        if fp:
            norm_fp = os.path.normpath(fp)
            self.checkpoint_path_edit.setText(norm_fp)
            self.settings.setValue("checkpoint_path", norm_fp)
            self.config_file_edit.clear()
            self.config_file = ""
            self.settings.setValue("config_file", "")
            self._sync_backbone_after_checkpoint_select(norm_fp)

    def _sync_backbone_after_checkpoint_select(self, ckpt_path: str):
        """If Base Model is pinned to a different backbone than the newly selected checkpoint, switch to Auto."""
        if self._closing or not hasattr(self, "backbone_combobox") or not ckpt_path:
            return
        explicit_bb = str(self.backbone_combobox.currentData() or "").strip()
        if not explicit_bb:
            return
        if ckpt_path.lower().startswith("hf://"):
            ckpt_bb = infer_backbone_from_hf_uri(ckpt_path) or "esm3_sm_open_v0"
        else:
            ckpt_bb = read_hparams_backbone(checkpoint_path=ckpt_path, default="esm3_sm_open_v0")
        if ckpt_bb != explicit_bb:
            self.backbone_combobox.blockSignals(True)
            self.backbone_combobox.setCurrentIndex(0)  # Auto (from checkpoint)
            self.backbone_combobox.blockSignals(False)
            self.selected_backbone = ""
            self.settings.setValue("selected_backbone", "")
            ck_short = BASE_MODEL_SPECS.get(ckpt_bb, {}).get("short_name", ckpt_bb)
            self.session.logger.info(
                f"Switched Base Model to 'Auto (from checkpoint)' to match selected {ck_short} checkpoint."
            )
            self._refresh_base_model_status()
            self._update_model_option_states()
            self._validate_file_paths()

    def _browse_python_env(self):
        w = getattr(self.session.ui, "main_window", None)
        folder_path = QFileDialog.getExistingDirectory(
            w, "Select Python/Conda Environment Folder", self.python_env_edit.text()
        )
        if folder_path:
            folder_path = os.path.normpath(folder_path)
            self.python_env_edit.setText(folder_path)
            self.python_env = folder_path
            self.settings.setValue("python_env", folder_path)

    def _browse_generic(self, line_edit, title, filter_str, settings_key=None):
        w = getattr(self.session.ui, "main_window", None)
        fp, _ = QFileDialog.getOpenFileName(w, title, self._current_base_repo(), filter_str)
        if fp:
            norm_fp = os.path.normpath(fp)
            line_edit.setText(norm_fp)
            if settings_key:
                self.settings.setValue(settings_key, norm_fp)

    def _browse_generic_dir(self, line_edit, title, settings_key=None):
        w = getattr(self.session.ui, "main_window", None)
        folder_path = QFileDialog.getExistingDirectory(w, title, self._current_base_repo())
        if folder_path:
            norm_fp = os.path.normpath(folder_path)
            line_edit.setText(norm_fp)
            if settings_key:
                self.settings.setValue(settings_key, norm_fp)

    # ---------------- Export Helpers (UI #5) -----------------
    def export_heatmap(self, output_path):
        """Programmatically export the 2D mutational landscape heatmap for the loaded CSV."""
        if not self.last_parsed_csv or not self.last_parsed_csv.all_singles_scores:
            raise ValueError("No loaded single-mutant CSV data available to export.")
        pal = self._get_active_palette()
        auto = self.auto_range_checkbox.isChecked()
        vmin = None if auto else self.range_min_spinbox.value()
        vmax = None if auto else self.range_max_spinbox.value()
        chain = self.viz_chain_id_combobox.currentText().strip() or self.last_parsed_csv.selected_chain
        return export_mutational_heatmap(
            parsed_csv=self.last_parsed_csv,
            output_path=output_path,
            palette_key=pal["key"],
            vmin=vmin,
            vmax=vmax,
            chain=chain,
        )

    def export_pair_card(self, output_path):
        """Programmatically export the Top-M categorical pair / multi-mutant legend card."""
        pairs = list(self.current_ranked_pairs)
        if not pairs and self.last_parsed_csv and (self.last_parsed_csv.multi_records or self.last_parsed_csv.double_records):
            pairs = select_top_m_pairs(
                self.last_parsed_csv,
                top_m=self.top_m_pairs_spinbox.value(),
                sort_by=self.top_m_rank_by_combo.currentData() or "combined_pred",
                priority=self.display_priority_combo.currentText(),
                diverse_positions=self.top_m_disjoint_checkbox.isChecked(),
            )
        if not pairs:
            raise ValueError("No multi-mutant entries available to export.")
        return export_pair_legend_card(ranked_pairs=pairs, output_path=output_path)

    def _handle_export_heatmap(self):
        if not self.last_parsed_csv:
            self._report_error("No CSV Loaded", "Load an ESM-MSR CSV before exporting a heatmap.", popup=True)
            return
        w = getattr(self.session.ui, "main_window", None)
        default_dir = os.path.dirname(self.loaded_csv_path) if self.loaded_csv_path else self._current_base_repo()
        stem = os.path.splitext(os.path.basename(self.loaded_csv_path))[0] if self.loaded_csv_path else "esm_msr"
        default_path = os.path.join(default_dir, f"{stem}_heatmap.png") if default_dir else f"{stem}_heatmap.png"
        fp, _ = QFileDialog.getSaveFileName(
            w, "Export 2D Mutational Heatmap", default_path,
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg);;All Files (*)",
        )
        if not fp:
            return
        if not os.path.splitext(fp)[1]:
            fp += ".png"
        try:
            out_abs = self.export_heatmap(fp)
            self._set_status(f"Exported 2D heatmap to {os.path.basename(out_abs)}.", level="success")
            self.session.logger.info(f"Exported ESM-MSR 2D heatmap to '{out_abs}'.")
        except Exception as e:
            self._report_error("Heatmap Export Failed", str(e), popup=True)

    def _handle_export_pair_card(self):
        w = getattr(self.session.ui, "main_window", None)
        default_dir = os.path.dirname(self.loaded_csv_path) if self.loaded_csv_path else self._current_base_repo()
        stem = os.path.splitext(os.path.basename(self.loaded_csv_path))[0] if self.loaded_csv_path else "esm_msr"
        default_path = os.path.join(default_dir, f"{stem}_top_pairs.png") if default_dir else f"{stem}_top_pairs.png"
        fp, _ = QFileDialog.getSaveFileName(
            w, "Export Top-M Pair Legend Card", default_path,
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg);;All Files (*)",
        )
        if not fp:
            return
        if not os.path.splitext(fp)[1]:
            fp += ".png"
        try:
            out_abs = self.export_pair_card(fp)
            self._set_status(f"Exported pair legend card to {os.path.basename(out_abs)}.", level="success")
            self.session.logger.info(f"Exported ESM-MSR pair legend card to '{out_abs}'.")
        except Exception as e:
            self._report_error("Pair Card Export Failed", str(e), popup=True)

    # ---------------- Interactive Ranked Results Table (UI #1) -----------------
    def _populate_results_table(self):
        if self._closing or not hasattr(self, "results_table"):
            return

        parsed = self.last_parsed_csv
        self.results_table.setSortingEnabled(False)
        self.results_table.clearContents()
        self.results_table.setRowCount(0)
        self.isolate_pair_button.setEnabled(False)

        if parsed is None or not parsed.ok:
            self.results_count_label.setText("")
            self.results_table.setSortingEnabled(True)
            return

        has_multis = bool(parsed.multi_records or parsed.double_records)
        view_choice = self.results_view_combo.currentText()
        if view_choice == "Auto":
            mode = self.display_mode_combo.currentText()
            if mode == "Top-M Ranked Pairs" and (self.current_ranked_pairs or has_multis):
                view_mode = "Ranked Pairs"
            elif "epistasis" in mode.lower() and has_multis:
                view_mode = "All Doubles"
            elif not parsed.single_records and has_multis:
                view_mode = "All Doubles"
            else:
                view_mode = "All Singles"
        else:
            view_mode = view_choice

        flt = self.results_filter_edit.text().strip().lower()

        if view_mode in ("Ranked Pairs", "All Doubles"):
            headers = ["Rank", "Mutation", "ΔΔG", "Epistasis", "Stage-1", "ΔRank", "Dist (Å)"]
            self.results_table.setColumnCount(len(headers))
            self.results_table.setHorizontalHeaderLabels(headers)

            if view_mode == "Ranked Pairs":
                pairs = list(self.current_ranked_pairs)
                if not pairs and has_multis:
                    pairs = select_top_m_pairs(
                        parsed,
                        top_m=self.top_m_pairs_spinbox.value(),
                        sort_by=self.top_m_rank_by_combo.currentData() or "combined_pred",
                        priority=self.display_priority_combo.currentText(),
                        diverse_positions=self.top_m_disjoint_checkbox.isChecked(),
                    )
                rows_src = [
                    {
                        "kind": "pair",
                        "rank": p.rank,
                        "color_hex": p.color_hex,
                        "chain": p.chain,
                        "mut_str": p.display_label(),
                        "raw_mut": p.mut_str,
                        "positions": [s["pos"] for s in p.site_entries()],
                        "score": p.combined_pred if p.combined_pred is not None else p.score,
                        "epi": p.epi_score,
                        "s1": p.stage1_additive_pred,
                        "rc": p.rank_change,
                        "dist": p.dist,
                    }
                    for p in pairs
                ]
            else:
                rows_src = []
                multi_src = parsed.multi_records or parsed.double_records
                for idx, rec in enumerate(multi_src, start=1):
                    mut_entries = rec.get("mutations")
                    mut_disp = (
                        " + ".join(s["mut_str"] for s in mut_entries)
                        if mut_entries
                        else f"{rec['mut1_str']} + {rec['mut2_str']}"
                    )
                    pos_list = (
                        list(rec["positions"])
                        if rec.get("positions")
                        else [rec["pos1"], rec["pos2"]]
                    )
                    rows_src.append({
                        "kind": "double",
                        "rank": rec.get("full_rank") if rec.get("full_rank") is not None else idx,
                        "color_hex": None,
                        "chain": rec["chain"],
                        "mut_str": mut_disp,
                        "raw_mut": rec["mut_str"],
                        "positions": pos_list,
                        "score": rec.get("combined_pred") if rec.get("combined_pred") is not None else rec.get("score"),
                        "epi": rec.get("epi_score"),
                        "s1": rec.get("stage1_additive_pred"),
                        "rc": rec.get("rank_change"),
                        "dist": rec.get("dist"),
                    })

            if flt:
                rows_src = [
                    r for r in rows_src
                    if flt in r["mut_str"].lower() or flt in r["raw_mut"].lower()
                ]

            total_n = len(rows_src)
            shown_rows = rows_src[:_MAX_TABLE_ROWS]
            self.results_table.setRowCount(len(shown_rows))

            for r_idx, r in enumerate(shown_rows):
                rank_item = _NumericTableWidgetItem(f"#{r['rank']}", int(r["rank"]))
                if r["color_hex"]:
                    rank_item.setIcon(_make_color_swatch_icon(r["color_hex"]))
                rank_item.setData(_USER_ROLE, {
                    "kind": r["kind"],
                    "rank": r["rank"],
                    "chain": r["chain"],
                    "positions": r["positions"],
                    "mut_str": r["mut_str"],
                })
                rank_item.setTextAlignment(_ALIGN_CENTER)
                self.results_table.setItem(r_idx, 0, rank_item)

                mut_item = QTableWidgetItem(r["mut_str"])
                self.results_table.setItem(r_idx, 1, mut_item)

                sc = r["score"]
                sc_item = _NumericTableWidgetItem(f"{sc:+.2f}" if sc is not None and np.isfinite(sc) else "—", sc)
                sc_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 2, sc_item)

                epi = r["epi"]
                epi_item = _NumericTableWidgetItem(f"{epi:+.2f}" if epi is not None and np.isfinite(epi) else "—", epi)
                epi_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 3, epi_item)

                s1 = r["s1"]
                s1_item = _NumericTableWidgetItem(f"{s1:+.2f}" if s1 is not None and np.isfinite(s1) else "—", s1)
                s1_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 4, s1_item)

                rc = r["rc"]
                if rc is not None and np.isfinite(rc):
                    rc_i = int(rc)
                    rc_txt = f"{rc_i:+d}" if rc_i != 0 else "0"
                else:
                    rc_i = None
                    rc_txt = "—"
                rc_item = _NumericTableWidgetItem(rc_txt, rc_i)
                rc_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 5, rc_item)

                dist = r["dist"]
                dist_item = _NumericTableWidgetItem(f"{dist:.1f}" if dist is not None and np.isfinite(dist) else "—", dist)
                dist_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 6, dist_item)

            self.results_count_label.setText(
                f"Showing {len(shown_rows):,} of {total_n:,}" if total_n > len(shown_rows) else f"{total_n:,} row(s)"
            )
        else:
            headers = ["Rank", "Mutation", "Pos", "ΔΔG", "WT", "MT"]
            self.results_table.setColumnCount(len(headers))
            self.results_table.setHorizontalHeaderLabels(headers)

            rows_src = []
            for idx, rec in enumerate(parsed.single_records, start=1):
                if flt and flt not in rec["mut_str"].lower() and flt not in format_res_pos(rec["pos_key"]).lower():
                    continue
                rows_src.append((idx, rec))

            total_n = len(rows_src)
            shown_rows = rows_src[:_MAX_TABLE_ROWS]
            self.results_table.setRowCount(len(shown_rows))

            for r_idx, (rank_num, rec) in enumerate(shown_rows):
                rank_item = _NumericTableWidgetItem(str(rank_num), rank_num)
                rank_item.setData(_USER_ROLE, {
                    "kind": "single",
                    "rank": rank_num,
                    "chain": rec["chain"],
                    "positions": [rec["pos_key"]],
                    "mut_str": rec["mut_str"],
                })
                rank_item.setTextAlignment(_ALIGN_CENTER)
                self.results_table.setItem(r_idx, 0, rank_item)

                self.results_table.setItem(r_idx, 1, QTableWidgetItem(rec["mut_str"]))

                pos_item = _NumericTableWidgetItem(format_res_pos(rec["pos_key"]), rec["pos"])
                pos_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 2, pos_item)

                sc = rec["score"]
                sc_item = _NumericTableWidgetItem(f"{sc:+.2f}" if np.isfinite(sc) else "—", sc)
                sc_item.setTextAlignment(_ALIGN_RIGHT | _ALIGN_VCENTER)
                self.results_table.setItem(r_idx, 3, sc_item)

                wt_item = QTableWidgetItem(rec["wt"])
                wt_item.setTextAlignment(_ALIGN_CENTER)
                self.results_table.setItem(r_idx, 4, wt_item)

                mt_item = QTableWidgetItem(rec["mut"])
                mt_item.setTextAlignment(_ALIGN_CENTER)
                self.results_table.setItem(r_idx, 5, mt_item)

            self.results_count_label.setText(
                f"Showing {len(shown_rows):,} of {total_n:,}" if total_n > len(shown_rows) else f"{total_n:,} row(s)"
            )

        self.results_table.resizeColumnsToContents()
        if self.results_table.columnCount() > 0:
            self.results_table.setColumnWidth(0, max(self.results_table.columnWidth(0) + 10, 50))
        self.results_table.setSortingEnabled(True)
        self.results_table.sortItems(0, _SORT_ASCENDING)
        self.results_table.horizontalHeader().setSortIndicator(0, _SORT_ASCENDING)

    def _get_selected_row_meta(self):
        row = self.results_table.currentRow()
        if row < 0:
            return None
        item = self.results_table.item(row, 0)
        if item is None:
            return None
        return item.data(_USER_ROLE)

    def _on_results_row_clicked(self, row, _col):
        item = self.results_table.item(row, 0)
        if item is None:
            return
        meta = item.data(_USER_ROLE)
        if not meta:
            return

        can_isolate = (meta.get("kind") == "pair" and bool(self.current_ranked_pairs))
        self.isolate_pair_button.setEnabled(can_isolate)

        model_id = self.viz_model_combobox.currentData()
        if not model_id:
            return
        chain = meta.get("chain") or self.viz_chain_id_combobox.currentText().strip()
        positions = meta.get("positions") or []
        if not positions:
            return

        pos_spec = ",".join(format_res_pos(p) for p in positions)
        res_spec = f"#{model_id}/{chain}:{pos_spec}" if chain else f"#{model_id}:{pos_spec}"
        try:
            run(self.session, f"select {res_spec}")
            run(self.session, f"view {res_spec} pad 0.35")
            self._set_status(f"Focused on {meta.get('mut_str', pos_spec)} ({res_spec}).", level="info")
        except Exception as e:
            self.session.logger.warning(f"Could not focus camera on {res_spec}: {e}")

    def _handle_isolate_selected_pair(self):
        meta = self._get_selected_row_meta()
        if not meta or meta.get("kind") != "pair":
            return
        self.isolate_pair_rank(int(meta["rank"]))

    def isolate_pair_rank(self, rank):
        """Spotlight a single Top-M ranked pair cleanly."""
        ok = isolate_ranked_pair(self.session, int(rank))
        if ok:
            self._set_status(f"Isolated Pair #{int(rank)}. Click 'Show All' to restore all pairs.", level="info")
        else:
            self._set_status(f"Pair #{int(rank)} is not currently rendered in Top-M mode.", level="warning")
        return ok

    def show_all_pairs(self):
        """Restore all Top-M ranked pairs, connectors, and legend labels."""
        ok = show_all_ranked_pairs(self.session)
        if ok:
            self._set_status(f"Showing all {len(self.current_ranked_pairs)} Top-M ranked pair(s).", level="info")
        return ok

    # ---------------- Subprocess Management & HuggingFace Downloads -----------------
    def _worker_is_running(self) -> bool:
        return bool(self.worker_proc is not None and self.worker_proc.state() != _PROC_NOT_RUNNING)

    def _is_any_task_running(self) -> bool:
        one_shot_active = bool(self.proc is not None and self.proc.state() != _PROC_NOT_RUNNING)
        return one_shot_active or bool(self._worker_busy)

    def _stop_cache_idle_timer(self):
        timer = getattr(self, "_cache_idle_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass

    def _arm_cache_idle_timer(self):
        self._stop_cache_idle_timer()
        if self._closing or not hasattr(self, "cache_timeout_spinbox"):
            return
        if not self._worker_is_running() or self._worker_busy:
            return
        mins = int(self.cache_timeout_spinbox.value())
        if mins > 0:
            self._cache_idle_timer.start(mins * 60 * 1000)

    def _refresh_cache_ui_state(self):
        if self._closing or not hasattr(self, "keep_model_cached_checkbox"):
            return
        enabled = self.keep_model_cached_checkbox.isChecked()
        alive = self._worker_is_running()
        show_frame = enabled or alive
        self.cache_options_frame.setVisible(show_frame)

        dev_txt = self.device_combobox.currentText() if hasattr(self, "device_combobox") else "cpu"
        is_accel = dev_txt.startswith("cuda") or dev_txt == "mps"
        self.cache_idle_policy_combobox.setEnabled(is_accel)
        if not is_accel:
            self.cache_idle_policy_combobox.setToolTip(
                "RAM offload applies only when running on GPU/MPS; CPU models are already resident in host RAM."
            )
        else:
            self.cache_idle_policy_combobox.setToolTip(
                "GPU/MPS idle memory behavior between runs:\n"
                "• RAM offload (free VRAM) [default]: frees GPU VRAM after each run while keeping fast CPU→GPU reload.\n"
                "• Keep on device: keeps weights resident on GPU/MPS until Timeout or Unload."
            )

        self.unload_model_button.setEnabled(alive and not self._worker_busy)

        state = self._worker_state
        meta = self._worker_meta or {}
        bb_key = meta.get("backbone") or ""
        bb_short = BASE_MODEL_SPECS.get(bb_key, {}).get("short_name", bb_key) if bb_key else ""
        dtype_s = meta.get("dtype") or ""
        dev_s = meta.get("device") or ""
        ckpt_s = meta.get("checkpoint") or ""
        wt_note = " + WT cache" if meta.get("has_wt_cache") else ""

        eff_bb = self._resolve_effective_backbone() if hasattr(self, "backbone_combobox") else "esm3_sm_open_v0"
        big_note = ""
        if eff_bb == "esmc_6b":
            big_note = " (Note: ESMC-6B uses ~12+ GB RAM/VRAM when cached)"

        style = "color: #555555; font-size: 11px;"
        if state == "starting":
            text = "Starting persistent model-cache worker..."
            style = "color: #1565c0; font-size: 11px;"
        elif state == "loading":
            lbl = bb_short or "model"
            text = f"Loading {lbl} ({dtype_s or dev_txt}) into persistent cache..."
            style = "color: #1565c0; font-size: 11px;"
        elif state == "loaded_device" and alive:
            detail = f"{bb_short} ({dtype_s}" + (f", {ckpt_s}" if ckpt_s else "") + f"){wt_note}"
            if self._worker_busy:
                text = f"Running on {dev_s}: {detail}"
                style = "color: #1565c0; font-size: 11px;"
            else:
                text = f"✓ Cached on {dev_s}: {detail} — ready for fast re-runs"
                style = "color: #1b7a3d; font-size: 11px;"
        elif state == "offloaded_cpu" and alive:
            detail = f"{bb_short} ({dtype_s}" + (f", {ckpt_s}" if ckpt_s else "") + f"){wt_note}"
            text = f"✓ Cached in CPU RAM: {detail} (VRAM freed) — fast reload on next Run"
            style = "color: #1b7a3d; font-size: 11px;"
        else:
            if self._worker_status_note:
                text = self._worker_status_note
                style = "color: #9a6700; font-size: 11px;"
            elif is_accel:
                pol = self.cache_idle_policy_combobox.currentData() or "offload_ram"
                pol_desc = "offloads to RAM to free VRAM between runs" if pol == "offload_ram" else "stays on device between runs"
                text = f"Cache idle (loads on first Run; {pol_desc}){big_note}"
            else:
                text = f"Cache idle (loads into RAM on first Run; skips disk load on repeat screens){big_note}"

        self.cache_status_label.setText(text)
        self.cache_status_label.setStyleSheet(style)
        if self.cache_options_frame.layout() is not None:
            self.cache_options_frame.layout().activate()

    def _on_keep_model_cached_toggled(self, checked):
        if self._closing:
            return
        self.settings.setValue("model_cache_enabled", bool(checked))
        if checked:
            self._worker_status_note = ""
        else:
            self._stop_cache_idle_timer()
            if self._worker_is_running() and not self._worker_busy:
                self._shutdown_worker(wait_ms=1000, silent=False, reason="caching turned off")
        self._refresh_cache_ui_state()

    def _on_cache_policy_changed(self, _idx=None):
        if self._closing or not hasattr(self, "cache_idle_policy_combobox"):
            return
        pol = str(self.cache_idle_policy_combobox.currentData() or "offload_ram")
        self.settings.setValue("model_cache_idle_policy", pol)
        if (
            pol == "offload_ram"
            and self._worker_is_running()
            and self._worker_ready
            and not self._worker_busy
            and self._worker_state == "loaded_device"
        ):
            dev_s = str((self._worker_meta or {}).get("device", ""))
            if dev_s.startswith("cuda") or dev_s == "mps":
                self._send_worker_cmd({"cmd": "offload"})
        self._refresh_cache_ui_state()

    def _on_cache_timeout_changed(self, val=None):
        if self._closing or not hasattr(self, "cache_timeout_spinbox"):
            return
        mins = int(self.cache_timeout_spinbox.value())
        self.settings.setValue("model_cache_timeout_min", mins)
        if self._worker_is_running() and not self._worker_busy:
            if mins > 0:
                self._arm_cache_idle_timer()
            else:
                self._stop_cache_idle_timer()
        self._refresh_cache_ui_state()

    def _on_cache_idle_timeout(self):
        if self._closing or self._worker_busy or not self._worker_is_running():
            return
        mins = int(self.cache_timeout_spinbox.value()) if hasattr(self, "cache_timeout_spinbox") else 10
        note = f"Auto-unloaded cached model after {mins} min idle."
        self.session.logger.info(f"[ESM-MSR Cache] {note}")
        self._append_log(f"[Cache] {note}")
        self._worker_status_note = note
        self._shutdown_worker(wait_ms=1000, silent=True, reason=f"idle timeout ({mins} min)")
        self._refresh_cache_ui_state()

    def _handle_unload_cached_model(self):
        if self._worker_busy:
            self._set_status("Cannot unload model while a prediction is running (click STOP to cancel).", level="warning")
            return
        if not self._worker_is_running():
            self._worker_state = "empty"
            self._worker_meta = {}
            self._refresh_cache_ui_state()
            return
        self._worker_status_note = "Model unloaded (RAM/VRAM freed — reloads on next Run)."
        self._shutdown_worker(wait_ms=1200, silent=False, reason="unloaded by user")
        self._set_status("Unloaded cached model and freed RAM/VRAM.", level="info")
        self._refresh_cache_ui_state()

    def _kill_process_tree(self, proc):
        """Terminate a QProcess and its child processes safely (never sending kill -9 0)."""
        if proc is None:
            return
        try:
            pid = proc.processId()
            # CRITICAL P0 GUARD: never send kill -9 0 (which would SIGKILL ChimeraX's own process group!)
            if pid and pid > 0:
                if platform.system() == "Windows":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        capture_output=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                else:
                    subprocess.run(["pkill", "-9", "-P", str(pid)], capture_output=True)
                    subprocess.run(["kill", "-9", str(pid)], capture_output=True)
            proc.kill()
            proc.waitForFinished(1000)
        except Exception as e:
            self.session.logger.error(f"Failed while terminating subprocess tree: {e}")

    def _send_worker_cmd(self, payload: dict) -> bool:
        if not self._worker_is_running():
            return False
        try:
            raw = (json.dumps(payload, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
            written = self.worker_proc.write(raw)
            return written is not None and int(written) >= 0
        except Exception as e:
            self.session.logger.error(f"Failed writing command to cached worker: {e}")
            return False

    def _cleanup_worker_work_root(self):
        """Clean up the worker's temp cache root if it survived a hard kill (SIGKILL / taskkill)."""
        wroot = getattr(self, "_worker_work_root", "") or ""
        self._worker_work_root = ""
        if wroot and os.path.isdir(wroot) and os.path.basename(wroot).startswith("esm_msr_worker_cache_"):
            try:
                shutil.rmtree(wroot, ignore_errors=True)
            except Exception:
                pass

    def _resolve_bundle_helper_script(self, filename: str, repo_dir: str = "") -> str:
        """Resolve a ChimeraX plugin helper script, falling back to Base Repo Dir after editable reinstalls."""
        primary = os.path.normpath(os.path.join(os.path.dirname(__file__), filename))
        if os.path.isfile(primary):
            return primary
        base = (repo_dir or self._current_base_repo() or "").strip()
        if base:
            fallback = os.path.normpath(os.path.join(os.path.expanduser(base), "ChimeraX-ESM_MSR", "src", filename))
            if os.path.isfile(fallback):
                return fallback
        return primary

    @staticmethod
    def _sanitize_inference_subprocess_env(process_env) -> None:
        """Strip ChimeraX host interpreter vars (e.g. PYTHONHOME / ChimeraX.app DYLD/LD entries) without dropping CUDA paths."""
        process_env.remove("PYTHONHOME")
        for var_name in (
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
            "DYLD_FRAMEWORK_PATH",
            "LD_LIBRARY_PATH",
        ):
            val = process_env.value(var_name, "")
            if not val:
                continue
            kept = [seg for seg in val.split(os.pathsep) if seg and "chimerax" not in seg.lower()]
            if len(kept) != len([seg for seg in val.split(os.pathsep) if seg]):
                if kept:
                    process_env.insert(var_name, os.pathsep.join(kept))
                else:
                    process_env.remove(var_name)

    def _shutdown_worker(self, wait_ms: int = 1000, silent: bool = False, reason: str = ""):
        self._stop_cache_idle_timer()
        self._pending_worker_job = None
        proc = self.worker_proc
        self.worker_proc = None
        self._worker_ready = False
        self._worker_busy = False
        self._worker_identity = None
        self._worker_active_job_id = ""
        self._worker_stdout_buf = ""
        self._worker_state = "empty"
        self._worker_meta = {}
        if proc is not None:
            for sig in (proc.readyReadStandardOutput, proc.errorOccurred, proc.finished):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            try:
                if proc.state() != _PROC_NOT_RUNNING:
                    try:
                        raw = (json.dumps({"cmd": "shutdown"}) + "\n").encode("utf-8")
                        proc.write(raw)
                        proc.closeWriteChannel()
                    except Exception:
                        pass
                    if not proc.waitForFinished(max(100, int(wait_ms))):
                        self._kill_process_tree(proc)
            finally:
                try:
                    proc.deleteLater()
                except Exception:
                    pass
            if not silent:
                note = f" ({reason})" if reason else ""
                self._append_log(f"[Cache] Persistent worker stopped{note}.")
        self._cleanup_worker_work_root()
        if not self._closing:
            self._refresh_cache_ui_state()

    def _ensure_worker_started(self, program: str, base_args, repo_dir: str) -> bool:
        """Start (or reuse) the persistent ``model_worker.py`` subprocess for ``(program, base_args, repo_dir)``."""
        identity = (str(program), tuple(str(a) for a in base_args), os.path.normpath(os.path.abspath(repo_dir)))
        if self._worker_is_running() and self._worker_identity == identity:
            return True

        worker_py = self._resolve_bundle_helper_script("model_worker.py", repo_dir=identity[2])
        if not os.path.isfile(worker_py):
            self._report_error(
                "Model Worker Script Missing",
                f"Could not find persistent worker script at '{worker_py}'. "
                "If you just ran 'devel install', quit (Cmd+Q / exit) and reopen ChimeraX.",
                popup=True,
            )
            return False

        if self._worker_is_running():
            self._append_log("[Cache] Python environment or Base Repo changed; restarting persistent worker...")
            self._shutdown_worker(wait_ms=1500, silent=True, reason="env changed")

        worker_args = list(base_args) + [worker_py, "--repo_dir", identity[2]]

        proc = QProcess()
        proc.setProcessChannelMode(_PROC_MERGED)
        proc.setWorkingDirectory(identity[2])

        process_env = QProcessEnvironment.systemEnvironment()
        self._sanitize_inference_subprocess_env(process_env)
        src_path = os.path.normpath(os.path.join(identity[2], "src"))
        current_pythonpath = process_env.value("PYTHONPATH", "")
        new_pythonpath = f"{src_path}{os.pathsep}{current_pythonpath}" if current_pythonpath else src_path
        process_env.insert("PYTHONPATH", new_pythonpath)
        process_env.insert("PYTHONUNBUFFERED", "1")
        process_env.insert("PYTHONUTF8", "1")
        process_env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(process_env)

        proc.readyReadStandardOutput.connect(self._on_worker_output)
        proc.errorOccurred.connect(self._on_worker_error)
        proc.finished.connect(self._on_worker_finished)

        self.worker_proc = proc
        self._worker_ready = False
        self._worker_identity = identity
        self._worker_stdout_buf = ""
        self._worker_state = "starting"
        self._worker_meta = {}
        self._worker_work_root = ""
        self._worker_status_note = ""
        self._refresh_cache_ui_state()

        self.session.logger.info(f"Starting persistent ESM-MSR model-cache worker: {program} {' '.join(worker_args)}")
        self._append_log(f"[Cache] Starting persistent worker ({os.path.basename(program)})...")
        proc.start(program, worker_args)
        return True

    def _launch_cached_worker_job(
        self,
        program: str,
        base_args,
        run_workdir: str,
        *,
        runner: str,
        argv,
        title_banner: str,
        init_msg: str,
        output_label_text: str = None,
    ):
        """Dispatch a screening job to the persistent model-cache worker."""
        self._stop_cache_idle_timer()
        self._worker_status_note = ""

        # Start/restart the worker BEFORE marking _worker_busy & _worker_active_job_id,
        # because switching Python Env / Base Repo triggers _shutdown_worker() which clears those flags.
        if not self._ensure_worker_started(program, base_args, self.base_repo_path):
            self._cleanup_temp_dir()
            return

        self._append_log(f"=== {title_banner} [Cached Worker] ===")
        self._append_log(f"CWD: {run_workdir}")
        self._append_log(f"RUNNER: {runner} {' '.join(shlex.quote(str(x)) for x in argv)}")

        self._active_task_kind = "inference"
        self._last_download_result = None
        self._last_setup_result = None
        self._last_error_summary = ""
        self._last_error_lines = []
        self._active_run_python = os.path.normpath(os.path.abspath(program)) if program and os.path.isfile(program) else ""
        self._user_stopped = False
        self._worker_user_stopped = False

        self._worker_job_seq += 1
        job_id = f"job_{self._worker_job_seq}"
        self._worker_active_job_id = job_id
        self._worker_busy = True

        self._set_status(init_msg, level="info")
        self.run_prediction_button.setVisible(False)
        self.stop_prediction_button.setVisible(True)
        self.load_button.setEnabled(False)
        self.load_last_output_button.setEnabled(False)
        if hasattr(self, "download_base_model_button"):
            self.download_base_model_button.setEnabled(False)
        if hasattr(self, "download_hf_lora_button"):
            self.download_hf_lora_button.setEnabled(False)
        if hasattr(self, "setup_env_button"):
            self.setup_env_button.setEnabled(False)
        if hasattr(self, "env_banner_setup_btn"):
            self.env_banner_setup_btn.setEnabled(False)
        if output_label_text is not None:
            self.prediction_output_label.setText(output_label_text)

        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)

        job_payload = {
            "cmd": "run",
            "job_id": job_id,
            "runner": str(runner),
            "argv": [str(a) for a in argv],
            "cwd": run_workdir,
        }

        self._refresh_cache_ui_state()
        if self._worker_ready:
            self._pending_worker_job = None
            self._send_worker_cmd(job_payload)
        else:
            self._pending_worker_job = job_payload

    def _reset_run_controls(self):
        if self._closing:
            return
        self.run_prediction_button.setVisible(True)
        self.run_prediction_button.setEnabled(True)
        self.stop_prediction_button.setVisible(False)
        self.stop_prediction_button.setEnabled(True)
        self.load_button.setEnabled(True)
        if hasattr(self, "download_base_model_button"):
            self.download_base_model_button.setEnabled(True)
        if hasattr(self, "download_hf_lora_button"):
            is_zs = hasattr(self, "zero_shot_checkbox") and self.zero_shot_checkbox.isChecked()
            self.download_hf_lora_button.setEnabled(not is_zs)
        if hasattr(self, "setup_env_button"):
            self.setup_env_button.setEnabled(True)
        if hasattr(self, "env_banner_setup_btn"):
            self.env_banner_setup_btn.setEnabled(True)
        self._refresh_load_last_output_button()
        self._refresh_cache_ui_state()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

    def _resolve_repo_and_python_env(self):
        raw_repo = self.base_repo_path_edit.text().strip()
        raw_env = self.python_env_edit.text().strip()
        self.settings.setValue("python_env", raw_env)
        self.settings.setValue("base_repo_path", raw_repo)

        if not raw_repo or not os.path.isdir(os.path.expanduser(raw_repo)):
            self._report_error(
                "Invalid Repository Path",
                "Base Repo Dir does not exist. Select the root directory of the esm-msr repository.",
                popup=True,
            )
            return None, None, None
        self.base_repo_path = os.path.normpath(os.path.abspath(os.path.expanduser(raw_repo)))
        self.python_env = raw_env
        if not raw_env:
            msg = "No ESM-MSR Python environment is configured yet."
            if not self._offer_env_setup_if_missing(msg):
                self._report_error("Invalid Python Environment", msg, popup=True)
            return None, None, None
        program, base_args, env_err = resolve_python_command(raw_env, self.base_repo_path)
        if env_err or not program:
            if not self._offer_env_setup_if_missing(env_err or "ESM-MSR Python environment is not configured yet."):
                self._report_error("Invalid Python Environment", env_err or "Could not resolve Python executable.", popup=True)
            return None, None, None
        return self.base_repo_path, program, base_args

    def _launch_subprocess(
        self,
        program,
        full_args,
        run_workdir,
        *,
        task_kind: str,
        title_banner: str,
        init_msg: str,
        output_label_text: str = None,
    ):
        cmd_str = " ".join(shlex.quote(x) for x in [program] + full_args)
        self.session.logger.info(f"Working directory: {run_workdir}")
        self.session.logger.info(f"Launching ESM-MSR command: {cmd_str}")
        self._append_log(f"=== {title_banner} ===")
        self._append_log(f"CWD: {run_workdir}")
        self._append_log(f"CMD: {cmd_str}")

        self._active_task_kind = task_kind
        self._last_download_result = None
        self._last_setup_result = None
        self._last_error_summary = ""
        self._last_error_lines = []
        self._active_run_python = os.path.normpath(os.path.abspath(program)) if program and os.path.isfile(program) else ""
        self._user_stopped = False

        self.proc = QProcess()
        self.proc.setProcessChannelMode(_PROC_MERGED)
        self.proc.setWorkingDirectory(run_workdir)

        process_env = QProcessEnvironment.systemEnvironment()
        if task_kind == "setup_env":
            # Isolate environment installer from ChimeraX host variables so venv creation & pip run cleanly.
            for var_name in (
                "PYTHONHOME",
                "PYTHONPATH",
                "PYTHONUSERBASE",
                "PYTHONPLATLIBDIR",
                "PYTHONSTARTUP",
                "VIRTUAL_ENV",
                "CONDA_PREFIX",
                "CONDA_DEFAULT_ENV",
                "PYTHONNOUSERSITE",
                "DYLD_LIBRARY_PATH",
                "DYLD_FALLBACK_LIBRARY_PATH",
                "DYLD_FRAMEWORK_PATH",
                "LD_LIBRARY_PATH",
            ):
                process_env.remove(var_name)
            process_env.insert("PIP_DISABLE_PIP_VERSION_CHECK", "1")
            process_env.insert("PIP_NO_INPUT", "1")
            if hasattr(self, "toggle_log_button") and not self.toggle_log_button.isChecked():
                self.toggle_log_button.setChecked(True)
        else:
            self._sanitize_inference_subprocess_env(process_env)
            src_path = os.path.normpath(os.path.join(self.base_repo_path, "src"))
            current_pythonpath = process_env.value("PYTHONPATH", "")
            new_pythonpath = f"{src_path}{os.pathsep}{current_pythonpath}" if current_pythonpath else src_path
            process_env.insert("PYTHONPATH", new_pythonpath)
        process_env.insert("PYTHONUNBUFFERED", "1")
        process_env.insert("PYTHONUTF8", "1")
        process_env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(process_env)

        self.proc.readyReadStandardOutput.connect(self._on_proc_output)
        self.proc.errorOccurred.connect(self._on_proc_error)
        self.proc.finished.connect(self._on_proc_finished)

        self._set_status(init_msg, level="info")
        self.run_prediction_button.setVisible(False)
        self.stop_prediction_button.setVisible(True)
        self.load_button.setEnabled(False)
        self.load_last_output_button.setEnabled(False)
        if hasattr(self, "download_base_model_button"):
            self.download_base_model_button.setEnabled(False)
        if hasattr(self, "download_hf_lora_button"):
            self.download_hf_lora_button.setEnabled(False)
        if hasattr(self, "setup_env_button"):
            self.setup_env_button.setEnabled(False)
        if hasattr(self, "env_banner_setup_btn"):
            self.env_banner_setup_btn.setEnabled(False)
        if output_label_text is not None:
            self.prediction_output_label.setText(output_label_text)

        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.proc.start(program, full_args)

    def start_env_setup(
        self,
        *,
        repo_dir: str,
        env_dir: str,
        base_python: str,
        backend: str = "cpu",
        skip_venv_create: bool = False,
        recreate: bool = False,
        dry_run: bool = False,
    ) -> bool:
        """Launch ``ChimeraX-ESM_MSR/src/setup_env.py`` asynchronously via QProcess."""
        if self._is_any_task_running():
            self._set_status("Another task is already running.", level="warning")
            return False
        # Release any idle persistent worker so modifying/recreating the venv never hits open file locks.
        if self._worker_is_running():
            self._shutdown_worker(wait_ms=1000, silent=True, reason="environment setup")

        clean_repo = os.path.normpath(os.path.abspath(os.path.expanduser(repo_dir or "")))
        clean_env = os.path.normpath(os.path.abspath(os.path.expanduser(env_dir or "")))
        download_portable = (base_python or "").strip() == AUTO_PORTABLE_PYTHON_SENTINEL
        if download_portable:
            cx_any = detect_chimerax_python(allow_any_version=True)
            clean_py = cx_any[0] if cx_any is not None else ""
        else:
            clean_py = os.path.normpath(os.path.abspath(os.path.expanduser(base_python or "")))
        if not is_valid_esm_msr_repo(clean_repo) or not os.path.isfile(os.path.join(clean_repo, "pyproject.toml")):
            self._report_error(
                "Invalid Repository Path",
                f"Base Repo Dir '{clean_repo}' does not contain pyproject.toml and src/esm_msr/inference.py.",
                popup=True,
            )
            return False
        if not clean_py or not os.path.isfile(clean_py):
            self._report_error(
                "Base Python Not Found",
                "Could not locate ChimeraX's host Python to bootstrap portable Python 3.11."
                if download_portable
                else f"Selected base Python executable does not exist: '{clean_py}'.",
                popup=True,
            )
            return False

        setup_script = self._resolve_bundle_helper_script("setup_env.py", repo_dir=clean_repo)
        if not os.path.isfile(setup_script):
            self._report_error(
                "Setup Script Missing",
                f"Could not find setup helper at '{setup_script}'. "
                "If you just ran 'devel install', quit (Cmd+Q / exit) and reopen ChimeraX.",
                popup=True,
            )
            return False

        # Sync Base Repo Dir immediately so paths stay aligned once setup completes
        if clean_repo != self.base_repo_path:
            self.base_repo_path = clean_repo
            if hasattr(self, "base_repo_path_edit"):
                self.base_repo_path_edit.setText(clean_repo)
            self.settings.setValue("base_repo_path", clean_repo)
            self._update_paths_from_base_repo(clean_repo, is_init=False)

        self._active_setup_env_dir = clean_env
        cmd_args = [
            "-u",
            setup_script,
            "--repo_dir", clean_repo,
            "--env_dir", clean_env,
            "--backend", backend or "cpu",
        ]
        if download_portable:
            cmd_args.append("--download_portable_python")
        if skip_venv_create:
            cmd_args.append("--skip_venv_create")
        if recreate:
            cmd_args.append("--recreate")
        if dry_run:
            cmd_args.append("--dry_run")

        self._current_stage_prefix = "[Setup] "
        self._launch_subprocess(
            clean_py,
            cmd_args,
            clean_repo,
            task_kind="setup_env",
            title_banner=f"ESM-MSR Environment Setup ({backend})",
            init_msg=f"Setting up ESM-MSR environment at '{clean_env}' ({backend})...",
        )
        return True

    def _handle_open_env_setup_dialog(self, _checked=False, *, force_clean_venv: bool = False, issue_hint: str = ""):
        if self._is_any_task_running():
            self._set_status("Another task is already running.", level="warning")
            return
        raw_repo = self._current_base_repo()
        if not raw_repo or not is_valid_esm_msr_repo(raw_repo):
            detected_repo, _ = detect_installed_base_repo(module_file=__file__)
            if detected_repo:
                raw_repo = detected_repo
        cur_env = self.python_env_edit.text().strip() if hasattr(self, "python_env_edit") else ""
        if cur_env and self._runtime_broken_env:
            norm_cur = os.path.normpath(os.path.abspath(os.path.expanduser(cur_env)))
            if norm_cur == self._runtime_broken_env:
                force_clean_venv = True
                if not issue_hint and self._runtime_broken_reason:
                    issue_hint = f"Previous run failed: {self._runtime_broken_reason}."
        initial_env_dir = ""
        auto_recreate = False
        banner_parts = []
        if issue_hint:
            banner_parts.append(issue_hint)

        if cur_env:
            exp = os.path.normpath(os.path.expanduser(cur_env))
            cand_dir = ""
            if os.path.isfile(exp):
                parent = os.path.dirname(exp)
                cand_dir = (
                    os.path.dirname(parent)
                    if os.path.basename(parent).lower() in ("bin", "scripts")
                    else parent
                )
            elif os.sep in exp or (os.altsep and os.altsep in exp):
                cand_dir = exp
            if cand_dir:
                health = inspect_python_env_health(cur_env)
                if health["is_conda"] or is_conda_env_dir(cand_dir):
                    # Never overwrite/recreate inside a Conda env; direct users to a clean isolated venv instead.
                    initial_env_dir = _EnvSetupDialog._default_env_dir(raw_repo)
                    if not health["healthy"]:
                        banner_parts.append(
                            f"Current Conda env ({cand_dir}) has issues: {health['summary']}. "
                            f"Creating a fresh isolated venv at '{initial_env_dir}' avoids conda/pip conflicts."
                        )
                    else:
                        banner_parts.append(
                            f"Current Python Env points to a Conda env ({cand_dir}). "
                            f"Installing to an isolated venv at '{initial_env_dir}' leaves your Conda env untouched."
                        )
                else:
                    initial_env_dir = cand_dir
                    if (not health["healthy"]) or force_clean_venv:
                        auto_recreate = True
                        if not health["healthy"]:
                            banner_parts.append(
                                f"Detected contaminated/outdated venv ({health['summary']}). "
                                "'Recreate environment from scratch' has been pre-selected."
                            )

        # If target isolated venv already exists and is unhealthy (or repair requested), pre-select recreate
        check_target = initial_env_dir or _EnvSetupDialog._default_env_dir(raw_repo)
        if check_target and os.path.isdir(check_target) and not is_conda_env_dir(check_target):
            t_health = inspect_python_env_health(check_target)
            if (not t_health["healthy"]) or force_clean_venv:
                auto_recreate = True

        parent = getattr(getattr(self.session, "ui", None), "main_window", None)
        dlg = _EnvSetupDialog(
            parent=parent,
            base_repo_path=raw_repo,
            initial_env_dir=initial_env_dir,
            auto_recreate=auto_recreate,
            issue_banner=" ".join(banner_parts),
        )
        if dlg.exec() != _DIALOG_ACCEPTED:
            return
        req = dlg.get_request()
        self.start_env_setup(
            repo_dir=req["repo_dir"],
            env_dir=req["env_dir"],
            base_python=req["base_python"],
            backend=req["backend"],
            skip_venv_create=req["skip_venv_create"],
            recreate=req["recreate"],
        )

    def start_base_model_download(self, backbone=None, local_dir=None, hf_token=None, force=False):
        """Launch ``python -m esm_msr.downloads base`` in the configured Python environment."""
        if self._is_any_task_running():
            self._set_status("Another task is already running.", level="warning")
            return False

        repo_dir, program, base_args = self._resolve_repo_and_python_env()
        if not repo_dir:
            return False

        bb = normalize_backbone_name(backbone or self._resolve_effective_backbone())
        spec = BASE_MODEL_SPECS.get(bb, BASE_MODEL_SPECS["esm3_sm_open_v0"])
        dl_args = ["-m", "esm_msr.downloads", "base", "--backbone", bb]
        if local_dir:
            dl_args += ["--local_dir", resolve_user_path(local_dir, repo_dir)]
        if hf_token:
            dl_args += ["--hf_token", hf_token]
        if force:
            dl_args += ["--force"]

        self._current_stage_prefix = f"[{spec['short_name']}] "
        self._launch_subprocess(
            program,
            list(base_args) + dl_args,
            repo_dir,
            task_kind="download_base",
            title_banner=f"Download Base Model ({spec['short_name']})",
            init_msg=f"Downloading {spec['short_name']} ({spec['approx_size']}) from HuggingFace ({spec['repo_id']})...",
        )
        return True

    def _handle_download_base_model(self):
        bb = self._resolve_effective_backbone()
        spec = BASE_MODEL_SPECS.get(bb, BASE_MODEL_SPECS["esm3_sm_open_v0"])
        base_repo = self.base_repo_path_edit.text().strip() if hasattr(self, "base_repo_path_edit") else self.base_repo_path
        raw_loc = self.base_model_loc_edit.text().strip() if hasattr(self, "base_model_loc_edit") else ""
        resolved_loc = resolve_user_path(raw_loc, base_repo) if raw_loc else ""
        is_cached, cached_path = detect_local_base_model_cache(bb, resolved_loc)
        if is_cached:
            self._refresh_base_model_status()
            self._set_status(f"{spec['short_name']} is already cached locally ({cached_path}).", level="success")
            self.session.logger.info(f"{spec['short_name']} weights already cached at: {cached_path}")
            return
        # Guard against downloading into a Base Weights folder that already contains a DIFFERENT backbone's weights
        target_local_dir = resolved_loc or None
        if target_local_dir:
            for other_bb in BASE_MODEL_SPECS:
                if other_bb != bb and detect_local_base_model_cache(other_bb, target_local_dir)[0]:
                    other_short = BASE_MODEL_SPECS[other_bb]["short_name"]
                    self.session.logger.warning(
                        f"Base Weights folder '{target_local_dir}' already holds {other_short} weights; "
                        f"downloading {spec['short_name']} to the standard HuggingFace cache instead."
                    )
                    target_local_dir = None
                    break
        self.start_base_model_download(backbone=bb, local_dir=target_local_dir)

    def start_hf_lora_download(
        self,
        repo_id: str = DEFAULT_HF_LORA_REPO,
        *,
        subfolder: str = "",
        seed_filename=None,
        all_seeds: bool = True,
        local_dir=None,
        hf_token=None,
        force: bool = False,
    ):
        """Launch ``python -m esm_msr.downloads lora`` in the configured Python environment."""
        if self._is_any_task_running():
            self._set_status("Another task is already running.", level="warning")
            return False

        repo_dir, program, base_args = self._resolve_repo_and_python_env()
        if not repo_dir:
            return False

        clean_repo = (repo_id or DEFAULT_HF_LORA_REPO).strip()
        repo_short = clean_repo.split("/")[-1] if "/" in clean_repo else clean_repo
        eff_local_dir = (
            resolve_user_path(local_dir, repo_dir)
            if local_dir
            else os.path.normpath(os.path.join(repo_dir, "LoRA_models", repo_short))
        )
        dl_args = ["-m", "esm_msr.downloads", "lora", "--repo_id", clean_repo, "--local_dir", eff_local_dir]
        if subfolder:
            dl_args += ["--subfolder", subfolder]
        if seed_filename:
            dl_args += ["--seed", seed_filename]
        if all_seeds:
            dl_args.append("--all_seeds")
        if hf_token:
            dl_args += ["--hf_token", hf_token]
        if force:
            dl_args.append("--force")

        self._current_stage_prefix = "[HF LoRA] "
        self._launch_subprocess(
            program,
            list(base_args) + dl_args,
            repo_dir,
            task_kind="download_lora",
            title_banner=f"Download HF LoRA ({clean_repo})",
            init_msg=f"Downloading LoRA checkpoints from HuggingFace '{clean_repo}'...",
        )
        return True

    def _handle_open_hf_lora_dialog(self):
        if self._is_any_task_running():
            self._set_status("Another task is already running.", level="warning")
            return
        raw_repo = self.base_repo_path_edit.text().strip()
        repo_dir = os.path.normpath(os.path.abspath(os.path.expanduser(raw_repo))) if raw_repo else self.base_repo_path
        parent = getattr(getattr(self.session, "ui", None), "main_window", None)
        dlg = _HFLoRADownloadDialog(parent=parent, base_repo_path=repo_dir, default_repo=DEFAULT_HF_LORA_REPO, auto_fetch=True)
        if dlg.exec() != _DIALOG_ACCEPTED:
            return
        req = dlg.get_request()
        if req["action_mode"] == "use_existing" and req["existing_checkpoint_path"]:
            ckpt = req["existing_checkpoint_path"]
            self.checkpoint_path_edit.setText(ckpt)
            self.settings.setValue("checkpoint_path", ckpt)
            self.config_file_edit.clear()
            self.config_file = ""
            self.settings.setValue("config_file", "")
            self._sync_backbone_after_checkpoint_select(ckpt)
            self._sync_default_lora_alphas()
            self._refresh_base_model_status()
            self._validate_file_paths()
            self._set_status(f"Selected existing LoRA checkpoint: {os.path.basename(ckpt)}.", level="success")
            return
        self.start_hf_lora_download(
            repo_id=req["repo_id"],
            subfolder=req["subfolder"],
            seed_filename=req["seed_filename"],
            all_seeds=req["all_seeds"],
            local_dir=req["local_dir"],
            hf_token=req["hf_token"],
        )

    def _stop_prediction_script(self, silent=False):
        if self._worker_busy and self.worker_proc is not None:
            self._user_stopped = True
            self._worker_user_stopped = True
            self._pending_worker_job = None
            self._stop_cache_idle_timer()
            if not silent:
                self.session.logger.warning("Terminating cached model worker process tree...")
                self._set_status("Terminating prediction process...", level="warning")
                self._append_log("[STOP] Terminating cached model worker process tree...")
            proc = self.worker_proc
            self.worker_proc = None
            for sig in (proc.readyReadStandardOutput, proc.errorOccurred, proc.finished):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            self._worker_ready = False
            self._worker_busy = False
            self._worker_identity = None
            self._worker_active_job_id = ""
            self._worker_stdout_buf = ""
            self._worker_state = "empty"
            self._worker_meta = {}
            self._worker_status_note = "Cache cleared (stopped by user — reloads on next Run)."
            try:
                self._kill_process_tree(proc)
            finally:
                try:
                    proc.deleteLater()
                except Exception:
                    pass
                self._cleanup_worker_work_root()
                self._cleanup_temp_dir()
                self._reset_run_controls()
                if not silent:
                    self.prediction_output_label.setText("Predicted output file: Terminated")
                    self._set_status("Execution stopped by user (model cache cleared).", level="warning")
            return

        if self.proc and self.proc.state() != _PROC_NOT_RUNNING:
            self._user_stopped = True
            if not silent:
                self.session.logger.warning("Terminating prediction process tree...")
                self._set_status("Terminating prediction process...", level="warning")
                self._append_log("[STOP] Terminating prediction process tree...")

            try:
                self._kill_process_tree(self.proc)
            except Exception as e:
                self.session.logger.error(f"Failed while stopping prediction process: {e}")
            finally:
                self._cleanup_temp_dir()
                self._reset_run_controls()
                if not silent:
                    self.prediction_output_label.setText("Predicted output file: Terminated")
                    self._set_status("Execution stopped by user.", level="warning")

    def _initiate_run_prediction_script(self):
        self.session.logger.info("****** Running prediction ******")

        if self._is_any_task_running():
            self._set_status("Prediction is already running.", level="warning")
            self.session.logger.warning("Prediction already running; ignoring new request.")
            return

        # Save current user fields to QSettings
        raw_repo = self.base_repo_path_edit.text().strip()
        raw_env = self.python_env_edit.text().strip()
        raw_out_csv = self.script_output_csv_path_edit.text().strip()
        raw_ckpt = self.checkpoint_path_edit.text().strip()
        raw_cfg = self.config_file_edit.text().strip()
        raw_base_loc = self.base_model_loc_edit.text().strip()

        self.settings.setValue("python_env", raw_env)
        self.settings.setValue("base_repo_path", raw_repo)
        self.settings.setValue("script_output_csv_path", raw_out_csv)
        self.settings.setValue("checkpoint_path", raw_ckpt)
        self.settings.setValue("config_file", raw_cfg)
        self.settings.setValue("base_model_loc", raw_base_loc)
        self.settings.setValue("compute_device", self.device_combobox.currentText())
        self.settings.setValue("compute_dtype", self.model_dtype_combobox.currentText())
        self.settings.setValue("compute_batch_size", int(self.batch_size_spinbox.value()))
        if hasattr(self, "keep_model_cached_checkbox"):
            self.settings.setValue("model_cache_enabled", bool(self.keep_model_cached_checkbox.isChecked()))
        if hasattr(self, "cache_idle_policy_combobox"):
            self.settings.setValue(
                "model_cache_idle_policy",
                str(self.cache_idle_policy_combobox.currentData() or "offload_ram"),
            )
        if hasattr(self, "cache_timeout_spinbox"):
            self.settings.setValue("model_cache_timeout_min", int(self.cache_timeout_spinbox.value()))

        is_fast_doubles = self.radio_fast_doubles.isChecked()
        is_combinatorial = hasattr(self, "radio_combinatorial") and self.radio_combinatorial.isChecked()
        is_zero_shot = self.zero_shot_checkbox.isChecked()
        selected_backbone = str(self.backbone_combobox.currentData() or "").strip() if hasattr(self, "backbone_combobox") else ""
        eff_backbone = self._resolve_effective_backbone()
        is_esmc = is_esmc_backbone_name(eff_backbone)
        use_per_head_alpha = (not is_zero_shot) and self.per_head_alpha_checkbox.isChecked()
        use_per_head_mask = (not is_zero_shot) and self.per_head_mask_checkbox.isChecked()
        cal_enabled = (not is_zero_shot) and self.enable_calibration_checkbox.isChecked()
        use_manual_cal = cal_enabled and self.manual_cal_checkbox.isChecked()
        is_manual_zero_alpha = (
            (not use_per_head_alpha and self.sigma_spinbox.value() == 0.0)
            or (
                use_per_head_alpha
                and self.lora_alpha_wt_spinbox.value() == 0.0
                and self.lora_alpha_mt_spinbox.value() == 0.0
            )
        )

        # ---- PRE-FLIGHT VALIDATION (all checks BEFORE creating temp dirs or exporting PDB) ----
        if not raw_repo or not os.path.isdir(os.path.expanduser(raw_repo)):
            self._report_error(
                "Invalid Repository Path",
                "Base Repo Dir does not exist. Select the root directory of the esm-msr repository.",
                popup=True,
            )
            return

        self.base_repo_path = os.path.normpath(os.path.abspath(os.path.expanduser(raw_repo)))
        self.python_script_path = os.path.normpath(os.path.join(self.base_repo_path, "src", "esm_msr", "inference.py"))
        if not os.path.isfile(self.python_script_path):
            self._report_error(
                "Inference Script Missing",
                f"Could not find inference script at '{self.python_script_path}'. Check Base Repo Dir.",
                popup=True,
            )
            return

        if not raw_out_csv:
            self._report_error(
                "Missing Output CSV",
                "An Output CSV path is required to run inference.",
                popup=True,
            )
            return
        resolved_out_csv = resolve_user_path(raw_out_csv, self.base_repo_path)
        out_dir = os.path.dirname(resolved_out_csv)

        # Resolve Python executable / conda environment
        self.python_env = raw_env
        program, base_args, env_err = resolve_python_command(raw_env, self.base_repo_path)
        if env_err or not program:
            if not self._offer_env_setup_if_missing(env_err or "ESM-MSR Python environment is not configured yet."):
                self._report_error("Invalid Python Environment", env_err or "Could not resolve Python executable.", popup=True)
            return

        # Fast disk-only package sanity check (offers one-click setup in interactive GUI; warning only headless)
        if os.path.isfile(program):
            _has_esm_msr, has_esm, has_torch = inspect_python_env_packages(program)
            missing_pkgs = [p for p, ok in (("torch", has_torch), ("esm", has_esm)) if not ok]
            if missing_pkgs:
                warn_msg = (
                    f"Selected Python environment ({program}) appears to be missing: {', '.join(missing_pkgs)}. "
                    "Use 'Setup...' to install dependencies or 'Auto-Detect' to select your msr_venv environment."
                )
                self.session.logger.warning(warn_msg)
                self._append_log(f"[WARNING] {warn_msg}")
                if self._offer_env_setup_if_missing(
                    f"The selected Python environment is missing required packages: {', '.join(missing_pkgs)}."
                ):
                    return

        # Resolve & validate checkpoint / config (skipped when Zero-shot preset is active)
        resolved_ckpt = ""
        resolved_cfg = ""
        is_hf_ckpt = raw_ckpt.lower().startswith("hf://")
        if not is_zero_shot:
            resolved_ckpt = raw_ckpt if is_hf_ckpt else (resolve_user_path(raw_ckpt, self.base_repo_path) if raw_ckpt else "")
            resolved_cfg = resolve_user_path(raw_cfg, self.base_repo_path) if raw_cfg else ""

            if resolved_ckpt and not is_hf_ckpt and not os.path.isfile(resolved_ckpt):
                self._report_error("Missing Checkpoint", f"Checkpoint file does not exist: '{resolved_ckpt}'.", popup=True)
                return
            if resolved_cfg and not os.path.isfile(resolved_cfg):
                self._report_error("Missing Config File", f"LoRA config file does not exist: '{resolved_cfg}'.", popup=True)
                return

            if (is_fast_doubles or is_combinatorial) and not resolved_ckpt and not resolved_cfg and not is_manual_zero_alpha:
                mode_lbl = "Mode 4 (Combinatorial Screen)" if is_combinatorial else "Mode 3 (Fast Top-N Multis)"
                self._report_error(
                    "Checkpoint Required",
                    f"{mode_lbl} requires a LoRA checkpoint (.safetensors, .ckpt, or hf://...), "
                    "a LoRA Config, or 'Zero-shot (pretrained base model)' mode.",
                    popup=True,
                )
                return

            if not resolved_ckpt:
                if not resolved_cfg and not is_manual_zero_alpha:
                    self._report_error(
                        "Checkpoint or Zero-Shot Configuration Required",
                        "No checkpoint was provided. Either:\n"
                        "  1. Check 'Zero-shot (pretrained base model)' for standard zero-shot inference,\n"
                        "  2. Select or download a checkpoint (.safetensors / .ckpt / hf://...), OR\n"
                        "  3. Provide a LoRA Config (JSON/YAML) or set Sigma (σ) = 0.0.",
                        popup=True,
                    )
                    return
                self.session.logger.warning(
                    "No checkpoint provided; omitting --checkpoint_path for manual zero-LoRA / uninitialized weights mode."
                )
            elif not is_hf_ckpt and not resolved_cfg:
                sibling_hparams = os.path.join(os.path.dirname(resolved_ckpt), "hparams.yaml")
                if not os.path.isfile(sibling_hparams):
                    self._report_error(
                        "Missing LoRA Config",
                        f"No LoRA Config was specified and 'hparams.yaml' was not found alongside '{resolved_ckpt}'. "
                        "Please specify a LoRA Config (JSON/YAML).",
                        popup=True,
                    )
                    return

            if selected_backbone and ((resolved_ckpt and not is_hf_ckpt) or resolved_cfg):
                ckpt_bb = read_hparams_backbone(
                    config_path=resolved_cfg,
                    checkpoint_path="" if is_hf_ckpt else resolved_ckpt,
                    default="esm3_sm_open_v0",
                )
                if ckpt_bb != selected_backbone:
                    bb_short = BASE_MODEL_SPECS.get(selected_backbone, {}).get("short_name", selected_backbone)
                    ck_short = BASE_MODEL_SPECS.get(ckpt_bb, {}).get("short_name", ckpt_bb)
                    self._report_error(
                        "Base Model / Checkpoint Mismatch",
                        f"Selected Base Model is {bb_short}, but the selected checkpoint/config targets {ck_short}.\n\n"
                        f"Either:\n"
                        f"  • Check 'Zero-shot (pretrained base model)' to run pretrained {bb_short},\n"
                        f"  • Select a LoRA checkpoint trained on {bb_short}, OR\n"
                        f"  • Set Base Model to 'Auto (from checkpoint)'.",
                        popup=True,
                    )
                    return

        resolved_base_loc = resolve_user_path(raw_base_loc, self.base_repo_path) if raw_base_loc else ""
        if resolved_base_loc and not os.path.exists(resolved_base_loc):
            self._report_error(
                "Invalid Base Weights Location",
                f"Specified Base Weights path does not exist: '{resolved_base_loc}'.",
                popup=True,
            )
            return

        # Scope-specific validation
        needs_pdb_export = self.radio_full.isChecked() or self.radio_explicit.isChecked() or is_fast_doubles or is_combinatorial
        current_model = None
        target_chain = self.pred_chain_id_combobox.currentText().strip()
        mutations_val = ""
        comb_valid_pos = []
        comb_strategy = "deterministic"
        comb_raw_max_muts = 0
        bb_tokens, bb_errors, bb_canon, bb_ref = self._get_backbone_muts_spec()
        if bb_errors:
            self._report_error(
                "Invalid Backbone Mutations",
                "Could not parse Backbone Muts:\n" + "\n".join(bb_errors[:4]),
                popup=True,
            )
            return

        if needs_pdb_export:
            model_id = self.pred_model_combobox.currentData()
            models = self.session.models.list(type=Structure)
            current_model = next((m for m in models if m.id_string == model_id), None)
            if not current_model:
                self._report_error(
                    "No Target Model",
                    "Selected target model not found. Open a structure in ChimeraX and click Refresh.",
                    popup=True,
                )
                return
            if not target_chain:
                self._report_error("Missing Chain", "Please specify a Target Chain before running inference.", popup=True)
                return
            # Catch water/ligand-only chains upfront when the structure has real residue/atom data
            model_residues = getattr(current_model, "residues", None)
            if model_residues is not None and len(model_residues) > 0:
                has_any_atoms = any(len(getattr(r, "atoms", ())) > 0 for r in model_residues)
                if has_any_atoms:
                    has_chain_ca = any(
                        getattr(r, "chain_id", None) == target_chain
                        and any(getattr(a, "name", "") == "CA" for a in getattr(r, "atoms", ()))
                        for r in model_residues
                    )
                    if not has_chain_ca:
                        self._report_error(
                            "No Protein Residues in Chain",
                            f"Chain '{target_chain}' on model #{current_model.id_string} contains no amino-acid Cα atoms "
                            "(it may contain only water, ions, or ligands). Please choose a protein chain.",
                            popup=True,
                        )
                        return
            if bb_tokens:
                model_bb_errs = self._check_backbone_muts_against_open_model(
                    bb_tokens, model_obj=current_model, chain_id=target_chain
                )
                if model_bb_errs:
                    self._report_error(
                        "Invalid Backbone Mutations for Target",
                        "\n".join(model_bb_errs[:4]),
                        popup=True,
                    )
                    return
            if self.radio_explicit.isChecked():
                mutations_val = self.mutations_edit.text().strip()
                if not mutations_val:
                    self._report_error(
                        "Missing Mutations",
                        "Direct Mutations mode is selected, but no mutations were entered (e.g. A12C,A12C:D15E).",
                        popup=True,
                    )
                    return
                if bb_tokens:
                    overlaps = self._find_backbone_scope_overlaps(bb_tokens)
                    if overlaps:
                        self._report_error(
                            "Overlapping Fixed Backbone Position",
                            f"Direct Mutations target locked backbone position(s): {', '.join(overlaps)} "
                            f"(fixed by Backbone Muts '{bb_canon}').\n\n"
                            "Remove the overlapping mutation(s) or clear Backbone Muts.",
                            popup=True,
                        )
                        return
            elif is_combinatorial:
                comb_valid_pos, comb_invalid = parse_combinatorial_positions(self.comb_positions_edit.text())
                if comb_invalid:
                    self._report_error(
                        "Invalid Combinatorial Positions",
                        f"Could not parse residue position(s): {', '.join(comb_invalid[:5])}. "
                        "Use comma-separated PDB indices (e.g. 12,15,28 or -2,15A).",
                        popup=True,
                    )
                    return
                if len(comb_valid_pos) < 2:
                    self._report_error(
                        "Positions Required",
                        "Mode 4 (Combinatorial Screen) requires at least 2 comma-separated residue positions "
                        "(e.g. 12,15,28). For a single position, use Mode 1 (Full Screen).",
                        popup=True,
                    )
                    return
                if bb_tokens:
                    overlaps = self._find_backbone_scope_overlaps(bb_tokens)
                    if overlaps:
                        self._report_error(
                            "Overlapping Fixed Backbone Position",
                            f"Combinatorial position(s) {', '.join(overlaps)} overlap fixed Backbone Muts '{bb_canon}'.\n\n"
                            "Remove the overlapping position(s) or clear Backbone Muts.",
                            popup=True,
                        )
                        return
                comb_strategy = str(self.comb_strategy_combobox.currentData() or "deterministic")
                comb_raw_max_muts = int(self.comb_max_muts_spinbox.value())
                if comb_strategy == "deterministic" and len(comb_valid_pos) > 4:
                    eff_m = len(comb_valid_pos) if comb_raw_max_muts <= 0 else min(comb_raw_max_muts, len(comb_valid_pos))
                    per_site = 17 if self.comb_exclude_mut_cp_checkbox.isChecked() else 19
                    est_n = combinatorial_space_size(len(comb_valid_pos), eff_m, [per_site] * len(comb_valid_pos))
                    full_n = combinatorial_space_size(len(comb_valid_pos), len(comb_valid_pos), [per_site] * len(comb_valid_pos))
                    ui = getattr(self.session, "ui", None)
                    is_interactive_gui = bool(getattr(ui, "is_gui", False)) and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
                    if is_interactive_gui:
                        yes_btn = _qt_enum(QMessageBox, "StandardButton", "Yes")
                        no_btn = _qt_enum(QMessageBox, "StandardButton", "No")
                        ans = QMessageBox.warning(
                            self.tool_window.ui_area,
                            "Exponential Combinatorial Cost Warning",
                            f"You selected {len(comb_valid_pos)} positions (>4; full space {full_n:,} combinations, growing as ~20^k).\n\n"
                            f"Deterministic mode (Max Muts = {eff_m}) will evaluate approximately {est_n:,} variants, "
                            f"which may take a very long time.\n\n"
                            f"Consider lowering 'Max Muts' or switching to 'Heuristic (MCMC)'.\n"
                            f"Continue with Deterministic evaluation anyway?",
                            yes_btn | no_btn,
                            no_btn,
                        )
                        if ans != yes_btn:
                            self._set_status("Combinatorial run cancelled (lower Max Muts or switch to MCMC).", level="warning")
                            return
                    else:
                        self.session.logger.warning(
                            f"Exponential combinatorial cost warning: {len(comb_valid_pos)} positions (>4; "
                            f"Deterministic Max Muts={eff_m} -> ~{est_n:,} variants); proceeding in non-interactive mode."
                        )

        # ---- ALL VALIDATIONS PASSED: ENSURE OUTPUT DIR, CREATE TEMP DIR / WORKDIR AND EXPORT PDB ----
        if out_dir and not os.path.isdir(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                self._report_error(
                    "Invalid Output Directory",
                    f"Could not create output CSV parent directory '{out_dir}': {e}",
                    popup=True,
                )
                return

        self._cleanup_temp_dir()
        try:
            self._temp_dir_to_cleanup = tempfile.mkdtemp(prefix="chimerax_esm_msr_run_")
            run_workdir = os.path.join(self._temp_dir_to_cleanup, "work")
            os.makedirs(run_workdir, exist_ok=True)

            self.script_input_structure_path = ""
            if needs_pdb_export and current_model is not None:
                safe_id = current_model.id_string.replace(":", "_").replace("/", "_")
                use_mmcif = model_needs_mmcif_export(current_model, target_chain=target_chain)
                ext, fmt = (".cif", "mmcif") if use_mmcif else (".pdb", "pdb")
                temp_model_filename = f"current_model_input_{safe_id}{ext}"
                temp_struct_path = os.path.join(self._temp_dir_to_cleanup, temp_model_filename)
                run(self.session, f'save "{chimerax_path(temp_struct_path)}" models #{current_model.id_string} format {fmt}')
                self.script_input_structure_path = temp_struct_path
        except Exception as e:
            self._cleanup_temp_dir()
            self._report_error("PDB Export Failed", f"Failed to export temporary PDB: {e}", popup=True)
            return

        # ---- BUILD CLI ARGUMENTS ----
        def _append_model_option_args(target_args):
            if selected_backbone:
                target_args += ["--backbone", selected_backbone]

            if is_zero_shot:
                target_args += [
                    "--zero_shot",
                    "--sigma", "0.0",
                    "--mask_strategy", "independent",
                    "--disable_calibration",
                ]
                if not is_esmc:
                    target_args += ["--plddt_mode", "one"]
                return

            if resolved_ckpt:
                target_args += ["--checkpoint_path", resolved_ckpt]

            if use_per_head_alpha:
                target_args += [
                    "--lora_alpha_wt", str(self.lora_alpha_wt_spinbox.value()),
                    "--lora_alpha_mt", str(self.lora_alpha_mt_spinbox.value()),
                ]
            else:
                target_args += ["--sigma", str(self.sigma_spinbox.value())]

            if use_per_head_mask:
                wt_m = self.wt_mask_combobox.currentData() or ""
                mt_m = self.mt_mask_combobox.currentData() or ""
                if wt_m:
                    target_args += ["--mask_strategy_wt", wt_m]
                if mt_m:
                    target_args += ["--mask_strategy_mt", mt_m]
            else:
                mask_val = self.mask_strategy_combobox.currentData() or ""
                if mask_val:
                    target_args += ["--mask_strategy", mask_val]

            plddt_val = (self.plddt_mode_combobox.currentData() or "") if not is_esmc else ""
            if plddt_val:
                target_args += ["--plddt_mode", plddt_val]

            if not cal_enabled:
                target_args += ["--disable_calibration"]
            elif use_manual_cal:
                target_args += [
                    "--cal_scale_wt", str(self.cal_scale_wt_spinbox.value()),
                    "--cal_bias_wt", str(self.cal_bias_wt_spinbox.value()),
                    "--cal_scale_mt", str(self.cal_scale_mt_spinbox.value()),
                    "--cal_bias_mt", str(self.cal_bias_mt_spinbox.value()),
                ]

            if resolved_cfg:
                if resolved_cfg.lower().endswith(".json"):
                    target_args += ["--lora_config", resolved_cfg]
                elif resolved_cfg.lower().endswith((".yaml", ".yml")):
                    target_args += ["--hparams_path", resolved_cfg]
                else:
                    self.session.logger.warning(
                        f"Unrecognized config extension for {resolved_cfg}; passing via --hparams_path."
                    )
                    target_args += ["--hparams_path", resolved_cfg]

        fast_order = int(self.fast_order_combobox.currentData() or 2) if hasattr(self, "fast_order_combobox") else 2
        if is_fast_doubles:
            fast_doubles_py = self._resolve_bundle_helper_script("fast_doubles.py", repo_dir=self.base_repo_path)
            if not os.path.isfile(fast_doubles_py):
                self._cleanup_temp_dir()
                self._report_error(
                    "Fast Multi-Mutant Script Missing",
                    f"Could not find helper script at '{fast_doubles_py}'. "
                    "If you just ran 'devel install', quit (Cmd+Q / exit) and reopen ChimeraX.",
                    popup=True,
                )
                return
            code_val = os.path.splitext(current_model.name)[0] if (current_model and current_model.name) else "protein"
            script_args = [
                fast_doubles_py,
                "--repo_dir", self.base_repo_path,
                "--pdb_file", self.script_input_structure_path,
                "--code", code_val,
                "--chain", target_chain,
                "--output_csv", resolved_out_csv,
                "--top_n", str(self.fast_top_n_spinbox.value()),
                "--order", str(fast_order),
                "--batch_size", str(self.batch_size_spinbox.value()),
                "--device", self.device_combobox.currentText(),
                "--model_dtype", self.model_dtype_combobox.currentText(),
            ]
            _append_model_option_args(script_args)

            if not self.fix_noncanonical_checkbox.isChecked():
                script_args += ["--skip_fix_noncanonical"]

            selected_res = self.selected_residues_edit.text().strip()
            if selected_res:
                flag = "--screen_residues_except" if self.screen_except_checkbox.isChecked() else "--screen_residues"
                if selected_res.startswith("-"):
                    script_args.append(f"{flag}={selected_res}")
                else:
                    script_args += [flag, selected_res]

            if self.fast_enable_dist_checkbox.isChecked():
                script_args += ["--distance_threshold", str(self.fast_dist_spinbox.value())]

            filter_all_cp = self.fast_filter_cys_pro_checkbox.isChecked()
            if filter_all_cp or self.exclude_wt_cys_checkbox.isChecked():
                script_args.append("--exclude_wt_cys")
            if filter_all_cp or self.exclude_wt_pro_checkbox.isChecked():
                script_args.append("--exclude_wt_pro")
            if filter_all_cp or self.exclude_mut_cys_checkbox.isChecked():
                script_args.append("--exclude_mut_cys")
            if filter_all_cp or self.exclude_mut_pro_checkbox.isChecked():
                script_args.append("--exclude_mut_pro")

            if resolved_base_loc:
                script_args += ["--base_model_loc", resolved_base_loc]
            if bb_canon:
                script_args += ["--backbone_mutation", bb_canon, "--backbone_ref", bb_ref]
        elif is_combinatorial:
            comb_py = self._resolve_bundle_helper_script("combinatorial_screen.py", repo_dir=self.base_repo_path)
            if not os.path.isfile(comb_py):
                self._cleanup_temp_dir()
                self._report_error(
                    "Combinatorial Screen Script Missing",
                    f"Could not find helper script at '{comb_py}'. "
                    "If you just ran 'devel install', quit (Cmd+Q / exit) and reopen ChimeraX.",
                    popup=True,
                )
                return
            code_val = os.path.splitext(current_model.name)[0] if (current_model and current_model.name) else "protein"
            pos_csv = ",".join(comb_valid_pos)
            script_args = [
                comb_py,
                "--repo_dir", self.base_repo_path,
                "--pdb_file", self.script_input_structure_path,
                "--code", code_val,
                "--chain", target_chain,
                "--output_csv", resolved_out_csv,
                "--strategy", comb_strategy,
                "--batch_size", str(self.batch_size_spinbox.value()),
                "--device", self.device_combobox.currentText(),
                "--model_dtype", self.model_dtype_combobox.currentText(),
            ]
            if pos_csv.startswith("-"):
                script_args.append(f"--positions={pos_csv}")
            else:
                script_args += ["--positions", pos_csv]

            if comb_raw_max_muts > 0:
                script_args += ["--max_mutations", str(comb_raw_max_muts)]

            if comb_strategy == "mcmc":
                script_args += [
                    "--temperature", str(self.comb_temp_spinbox.value()),
                    "--mcmc_steps", str(self.comb_steps_spinbox.value()),
                    "--mcmc_chains", str(self.comb_chains_spinbox.value()),
                    "--seed", str(self.comb_seed_spinbox.value()),
                ]

            _append_model_option_args(script_args)

            if not self.fix_noncanonical_checkbox.isChecked():
                script_args += ["--skip_fix_noncanonical"]

            if self.comb_exclude_mut_cp_checkbox.isChecked():
                script_args += ["--exclude_mut_cys", "--exclude_mut_pro"]

            if resolved_base_loc:
                script_args += ["--base_model_loc", resolved_base_loc]

            if self._should_skip_reverse():
                script_args += ["--skip_reverse"]

            if bb_canon:
                script_args += ["--backbone_mutation", bb_canon, "--backbone_ref", bb_ref]
        else:
            if bb_canon:
                bb_screen_py = self._resolve_bundle_helper_script("backbone_screen.py", repo_dir=self.base_repo_path)
                if not os.path.isfile(bb_screen_py):
                    self._cleanup_temp_dir()
                    self._report_error(
                        "Backbone Screen Script Missing",
                        f"Could not find helper script at '{bb_screen_py}'. "
                        "If you just ran 'devel install', quit (Cmd+Q / exit) and reopen ChimeraX.",
                        popup=True,
                    )
                    return
                script_args = [
                    bb_screen_py,
                    "--repo_dir", self.base_repo_path,
                    "--output_csv", resolved_out_csv,
                    "--backbone_mutation", bb_canon,
                    "--backbone_ref", bb_ref,
                ]
            else:
                script_args = [self.python_script_path, "--output_csv", resolved_out_csv]

            if self.radio_full.isChecked():
                script_args += [
                    "--pdb_file", self.script_input_structure_path,
                    "--code", os.path.splitext(current_model.name)[0] if current_model.name else "protein",
                    "--chain", target_chain,
                    "--mode", self.mode_combobox.currentText(),
                ]
                selected_res = self.selected_residues_edit.text().strip()
                if selected_res:
                    flag = "--screen_residues_except" if self.screen_except_checkbox.isChecked() else "--screen_residues"
                    if selected_res.startswith("-"):
                        script_args.append(f"{flag}={selected_res}")
                    else:
                        script_args += [flag, selected_res]
            elif self.radio_explicit.isChecked():
                script_args += [
                    "--pdb_file", self.script_input_structure_path,
                    "--code", os.path.splitext(current_model.name)[0] if current_model.name else "protein",
                    "--chain", target_chain,
                    "--mutations", mutations_val,
                ]

            script_args += [
                "--batch_size", str(self.batch_size_spinbox.value()),
                "--device", self.device_combobox.currentText(),
                "--model_dtype", self.model_dtype_combobox.currentText(),
            ]
            _append_model_option_args(script_args)

            if not self.fix_noncanonical_checkbox.isChecked():
                script_args += ["--skip_fix_noncanonical"]

            if self.enable_distance_checkbox.isChecked():
                script_args += ["--distance_threshold", str(self.distance_threshold_spinbox.value())]
                script_args += ["--calculate_distances"]
            else:
                script_args += ["--distance_threshold", "-1"]
                if bb_canon and bb_ref == "wt":
                    script_args += ["--calculate_distances"]

            if resolved_base_loc:
                script_args += ["--base_model_loc", resolved_base_loc]

            if self._should_skip_reverse():
                script_args += ["--skip_reverse"]

        # P1 #9: ALWAYS preserve base_args (including '-u') regardless of program name!
        full_args = list(base_args) + script_args

        self._active_run_output_csv = resolved_out_csv
        self._active_run_model_id = current_model.id_string if (needs_pdb_export and current_model is not None) else ""
        self._active_run_model_name = getattr(current_model, "name", "") if (needs_pdb_export and current_model is not None) else ""
        self._active_run_model_obj = current_model if (needs_pdb_export and current_model is not None) else None
        self._active_run_chain = target_chain if needs_pdb_export else ""
        self._last_run_was_fast_doubles = is_fast_doubles
        self._last_run_multi_order = fast_order if is_fast_doubles else 2
        self._last_run_was_combinatorial = is_combinatorial
        self._last_run_comb_strategy = comb_strategy if is_combinatorial else "deterministic"
        self._auto_select_top_m_on_load = False
        self._current_stage_prefix = (
            "[Stage 1/2] "
            if is_fast_doubles
            else (
                "[MCMC] "
                if (is_combinatorial and comb_strategy == "mcmc")
                else ("[Combinatorial] " if is_combinatorial else "")
            )
        )

        bb_short = BASE_MODEL_SPECS.get(eff_backbone, {}).get("short_name", eff_backbone)
        order_banner = (
            "2-Stage Fast Doubles"
            if fast_order == 2
            else (
                "2-Stage Fast Triples"
                if fast_order == 3
                else (
                    "2-Stage Fast Quads"
                    if fast_order == 4
                    else f"2-Stage Fast {fast_order}-Mutants"
                )
            )
        )
        if is_fast_doubles:
            run_banner = order_banner
            init_msg = f"[Stage 1/2] Initializing {bb_short} for fast singles scan..."
        elif is_combinatorial:
            strat_lbl = "MCMC" if comb_strategy == "mcmc" else "Deterministic"
            run_banner = f"Combinatorial {strat_lbl} ({len(comb_valid_pos)} pos)"
            init_msg = f"[Combinatorial] Initializing {bb_short} for {strat_lbl.lower()} combinatorial screen..."
        else:
            run_banner = "Inference"
            init_msg = f"Initializing {bb_short} and running inference..."
        if bb_canon:
            run_banner = f"{run_banner} | Fixed: {bb_canon} ({bb_ref})"

        use_cached_worker = bool(
            hasattr(self, "keep_model_cached_checkbox") and self.keep_model_cached_checkbox.isChecked()
        )
        if use_cached_worker:
            if is_fast_doubles:
                worker_runner = "fast_doubles"
            elif is_combinatorial:
                worker_runner = "combinatorial_screen"
            elif bb_canon:
                worker_runner = "backbone_screen"
            else:
                worker_runner = "inference"
            self._launch_cached_worker_job(
                program,
                base_args,
                run_workdir,
                runner=worker_runner,
                argv=script_args[1:],
                title_banner=f"ESM-MSR Run ({run_banner} | {bb_short})",
                init_msg=init_msg,
                output_label_text="Predicted output file: Processing...",
            )
        else:
            self._launch_subprocess(
                program,
                full_args,
                run_workdir,
                task_kind="inference",
                title_banner=f"ESM-MSR Run ({run_banner} | {bb_short})",
                init_msg=init_msg,
                output_label_text="Predicted output file: Processing...",
            )

    # ---------------- QProcess & Cached Worker Slots -----------------
    def _process_output_line(self, clean_chunk: str):
        """Parse one log/progress line from either a one-shot subprocess or the cached worker."""
        self._append_log(clean_chunk)

        # Capture concise Python exception or argparse error line for failure status banner
        if re.search(
            r"(?:ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|AssertionError|"
            r"RuntimeError|ValueError|OSError|KeyError|TypeError|SyntaxError|MemoryError|"
            r"OutOfMemoryError)\s*:|(?:^|\s)(?:error|ERROR)\s*:|symbol not found|dlopen\(|"
            r"numpy\.dtype size changed|_ARRAY_API|undefined symbol:|DLL load failed",
            clean_chunk,
        ):
            self._last_error_summary = clean_chunk[:180]
            self._last_error_lines.append(clean_chunk[:240])
            if len(self._last_error_lines) > 20:
                self._last_error_lines = self._last_error_lines[-20:]

        done_payload = parse_download_done_line(clean_chunk)
        if done_payload is not None:
            self._last_download_result = done_payload

        setup_prog = parse_setup_progress_line(clean_chunk)
        if setup_prog is not None:
            spct, smsg = setup_prog
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(spct)
            self._set_status(f"Setup ({spct}%): {smsg}", level="info")

        setup_done = parse_setup_done_line(clean_chunk)
        if setup_done is not None:
            self._last_setup_result = setup_done

        # Track multi-stage & cache banners cleanly
        if "[Stage 1/2]" in clean_chunk:
            self._current_stage_prefix = "[Stage 1/2] "
            self._set_status(clean_chunk, level="info")
        elif "[Selection]" in clean_chunk:
            self._current_stage_prefix = "[Selection] "
            self._set_status(clean_chunk, level="info")
        elif "[Stage 2/2]" in clean_chunk:
            self._current_stage_prefix = "[Stage 2/2] "
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self._set_status(clean_chunk, level="info")
        elif "[Combinatorial]" in clean_chunk:
            self._current_stage_prefix = "[Combinatorial] "
            self._set_status(clean_chunk, level="info")
        elif "[MCMC]" in clean_chunk:
            self._current_stage_prefix = "[MCMC] "
            self._set_status(clean_chunk, level="info")
        elif "[Cache]" in clean_chunk and self._worker_busy:
            self._set_status(clean_chunk, level="info")

        pct = parse_tqdm_progress(clean_chunk)
        if pct is not None:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(pct)

        if "|" in clean_chunk and ("it/s" in clean_chunk or "s/it" in clean_chunk or "%" in clean_chunk or "B/s" in clean_chunk):
            self._set_status(f"{self._current_stage_prefix}{clean_chunk}", level="info")
        else:
            self.session.logger.info(clean_chunk)

    def _finalize_inference_success(self, *, cache_hit: bool = False, elapsed_s=None):
        out_path = self._active_run_output_csv or resolve_user_path(
            self.script_output_csv_path_edit.text().strip(), self.base_repo_path
        )
        self.predicted_output_path = out_path
        self._last_run_model_id = self._active_run_model_id
        self._last_run_model_name = self._active_run_model_name
        self._last_run_model_obj = self._active_run_model_obj
        self._last_run_chain = self._active_run_chain
        self._auto_select_top_m_on_load = bool(self._last_run_was_fast_doubles or self._last_run_was_combinatorial)
        self._refresh_load_last_output_button()
        self._refresh_base_model_status()
        self.prediction_output_label.setText(f"Predicted output: {os.path.basename(out_path)}")
        cache_tag = " (cached model)" if cache_hit else ""
        if self._last_run_was_fast_doubles:
            ord_k = int(getattr(self, "_last_run_multi_order", 2) or 2)
            ord_title = (
                "Doubles"
                if ord_k == 2
                else ("Triples" if ord_k == 3 else ("Quads" if ord_k == 4 else f"{ord_k}-Mutants"))
            )
            self._set_status(
                f"Fast Top-N {ord_title} completed{cache_tag}. Click 'Load Last Output' to visualize Top-M Ranked Pairs.",
                level="success",
            )
        elif self._last_run_was_combinatorial:
            strat_title = "MCMC" if getattr(self, "_last_run_comb_strategy", "") == "mcmc" else "Deterministic"
            self._set_status(
                f"Combinatorial Screen ({strat_title}) completed{cache_tag}. Click 'Load Last Output' to visualize Top-M Ranked Pairs.",
                level="success",
            )
        else:
            self._set_status(
                f"Prediction completed{cache_tag}. Click 'Load Last Output' or 'Load CSV' to visualize.",
                level="success",
            )
        dt_note = f" in {float(elapsed_s):.1f}s" if elapsed_s is not None else ""
        self._append_log(f"[Done] Exit code 0{cache_tag}{dt_note} -> {out_path}")

    def _check_and_offer_env_repair_on_error(self):
        err_blob = "\n".join(self._last_error_lines or ([self._last_error_summary] if self._last_error_summary else []))
        env_crash_reason = classify_env_import_error(err_blob)
        if not env_crash_reason:
            return
        if self._active_run_python:
            self._runtime_broken_env = self._active_run_python
            self._runtime_broken_reason = env_crash_reason
        self._refresh_python_env_status()
        self._append_log(
            f"[Hint] {env_crash_reason}. Older or mixed conda/pip environments can cause this — "
            "click 'Repair / Clean Setup...' above to create a fresh isolated msr_venv."
        )
        ui = getattr(self.session, "ui", None)
        is_gui = bool(getattr(ui, "is_gui", False))
        if is_gui and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            parent = getattr(ui, "main_window", None)
            reply = QMessageBox.question(
                parent,
                "Repair ESM-MSR Python Environment?",
                f"{env_crash_reason}.\n\n"
                "This typically happens when upgrading an older environment or mixing conda and pip packages.\n\n"
                "Would you like to create a clean isolated msr_venv now?",
                _MSGBOX_YES | _MSGBOX_NO,
                _MSGBOX_YES,
            )
            if reply == _MSGBOX_YES:
                self._handle_open_env_setup_dialog(
                    force_clean_venv=True,
                    issue_hint=f"Previous run failed: {env_crash_reason}.",
                )

    def _on_worker_output(self):
        if self._closing or self.worker_proc is None:
            return
        try:
            raw_bytes = bytes(self.worker_proc.readAllStandardOutput())
            if not raw_bytes:
                return
            self._worker_stdout_buf += raw_bytes.decode("utf-8", errors="replace")
            # Split on CR or LF while preserving any incomplete trailing fragment in the buffer
            # so JSON worker events split across pipe reads are never truncated.
            parts = re.split(r"[\r\n]+", self._worker_stdout_buf)
            if self._worker_stdout_buf.endswith(("\n", "\r")):
                self._worker_stdout_buf = ""
                complete_lines = parts
            else:
                self._worker_stdout_buf = parts[-1]
                complete_lines = parts[:-1]

            for chunk in complete_lines:
                clean_chunk = chunk.strip()
                if not clean_chunk:
                    continue
                ev = parse_worker_event_line(clean_chunk)
                if ev is not None:
                    self._handle_worker_event(ev)
                else:
                    self._process_output_line(clean_chunk)
        except Exception as e:
            self.session.logger.error(f"Error reading cached worker output: {e}")

    def _handle_worker_event(self, ev: dict):
        if self._closing:
            return
        kind = str(ev.get("event", "")).strip().lower()
        if kind == "ready":
            self._worker_ready = True
            wroot = str(ev.get("work_root", "") or "").strip()
            if wroot:
                self._worker_work_root = wroot
            if self._worker_state == "starting":
                self._worker_state = "empty"
            self._refresh_cache_ui_state()
            if self._pending_worker_job is not None:
                job = self._pending_worker_job
                self._pending_worker_job = None
                self._send_worker_cmd(job)
        elif kind == "status":
            self._worker_state = str(ev.get("state", "empty") or "empty")
            self._worker_meta = {
                "backbone": ev.get("backbone", ""),
                "device": ev.get("device", ""),
                "dtype": ev.get("dtype", ""),
                "checkpoint": ev.get("checkpoint", ""),
                "zero_shot": bool(ev.get("zero_shot", False)),
                "offloaded": bool(ev.get("offloaded", False)),
                "has_wt_cache": bool(ev.get("has_wt_cache", False)),
                "message": ev.get("message", ""),
            }
            if self._worker_state in ("loaded_device", "offloaded_cpu", "loading"):
                self._worker_status_note = ""
            self._refresh_cache_ui_state()
        elif kind == "job_done":
            job_id = str(ev.get("job_id", ""))
            if self._worker_active_job_id and job_id and job_id != self._worker_active_job_id:
                return
            self._worker_busy = False
            self._worker_active_job_id = ""
            self._active_task_kind = ""
            self._cleanup_temp_dir()

            ok = bool(ev.get("ok", False))
            exit_code = int(ev.get("exit_code", 0 if ok else 1))
            err_msg = str(ev.get("error", "") or "")
            cache_hit = bool(ev.get("cache_hit", False))
            elapsed_s = ev.get("elapsed_s")

            if ok:
                self._reset_run_controls()
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(100)
                self.progress_bar.setVisible(True)
                self._finalize_inference_success(cache_hit=cache_hit, elapsed_s=elapsed_s)
            elif self._worker_user_stopped:
                self._reset_run_controls()
                self._refresh_base_model_status()
                self.prediction_output_label.setText("Predicted output file: Terminated")
                self._set_status("Execution stopped by user.", level="warning")
            else:
                if err_msg and not self._last_error_summary:
                    self._last_error_summary = err_msg[:180]
                self._reset_run_controls()
                if hasattr(self, "toggle_log_button") and not self.toggle_log_button.isChecked():
                    self.toggle_log_button.setChecked(True)
                err_hint = f" — {self._last_error_summary}" if self._last_error_summary else " Check Log Console / ChimeraX Log."
                self._refresh_base_model_status()
                self.prediction_output_label.setText("Predicted output file: Failed/Terminated")
                self._set_status(f"Script error (exit={exit_code}){err_hint}", level="error")
                self._append_log(f"[Failed] Cached worker job error (exit={exit_code}): {err_msg or 'see log above'}")
                self._check_and_offer_env_repair_on_error()

            self._user_stopped = False
            self._worker_user_stopped = False
            self._current_stage_prefix = ""

            # Post-job memory & idle lifecycle
            if not self.keep_model_cached_checkbox.isChecked():
                self._shutdown_worker(wait_ms=1000, silent=False, reason="caching disabled during run")
            else:
                pol = str(self.cache_idle_policy_combobox.currentData() or "offload_ram")
                dev_s = str((self._worker_meta or {}).get("device", ""))
                if (
                    pol == "offload_ram"
                    and self._worker_state == "loaded_device"
                    and (dev_s.startswith("cuda") or dev_s == "mps")
                ):
                    self._send_worker_cmd({"cmd": "offload"})
                self._arm_cache_idle_timer()
            self._refresh_cache_ui_state()
        elif kind == "error":
            msg = str(ev.get("message", "Unknown worker error"))
            self._append_log(f"[Cache Error] {msg}")
            self.session.logger.warning(f"Cached worker error: {msg}")

    def _on_worker_error(self, err):
        if self._closing or self._worker_user_stopped:
            return
        was_busy = bool(self._worker_busy)
        self.session.logger.error(f"Cached model worker QProcess error: {err}")
        self._append_log(f"[ERROR] Cached model worker QProcess error: {err}")
        self._stop_cache_idle_timer()
        self._pending_worker_job = None
        if was_busy:
            self._worker_busy = False
            self._worker_active_job_id = ""
            self._active_task_kind = ""
            if hasattr(self, "toggle_log_button") and not self.toggle_log_button.isChecked():
                self.toggle_log_button.setChecked(True)
            self._set_status(f"Worker Process Error ({err}). See expanded Log Console.", level="error")
            self.prediction_output_label.setText("Predicted output file: Failed to start / error")
            self._cleanup_temp_dir()
            self._reset_run_controls()
        if self.worker_proc is None or self.worker_proc.state() == _PROC_NOT_RUNNING:
            self._worker_ready = False
            self._worker_identity = None
            self._worker_state = "empty"
            self._worker_meta = {}
            if self.worker_proc is not None:
                try:
                    self.worker_proc.deleteLater()
                except Exception:
                    pass
                self.worker_proc = None
            self._refresh_cache_ui_state()

    def _on_worker_finished(self, exitCode, exitStatus):
        if self._closing:
            self._cleanup_temp_dir()
            return
        # Drain any trailing stdout before tearing down
        self._on_worker_output()
        if self._worker_stdout_buf.strip():
            tail = self._worker_stdout_buf.strip()
            self._worker_stdout_buf = ""
            ev = parse_worker_event_line(tail)
            if ev is not None:
                self._handle_worker_event(ev)
            else:
                self._process_output_line(tail)

        was_busy = bool(self._worker_busy)
        user_stopped = bool(self._worker_user_stopped)
        self._stop_cache_idle_timer()
        self._pending_worker_job = None
        self._worker_ready = False
        self._worker_busy = False
        self._worker_identity = None
        self._worker_active_job_id = ""
        self._worker_state = "empty"
        self._worker_meta = {}

        if self.worker_proc is not None:
            try:
                self.worker_proc.deleteLater()
            except Exception:
                pass
            self.worker_proc = None
        self._cleanup_worker_work_root()

        if was_busy:
            self._active_task_kind = ""
            self._cleanup_temp_dir()
            self._reset_run_controls()
            if user_stopped:
                self.prediction_output_label.setText("Predicted output file: Terminated")
                self._set_status("Execution stopped by user.", level="warning")
            else:
                if hasattr(self, "toggle_log_button") and not self.toggle_log_button.isChecked():
                    self.toggle_log_button.setChecked(True)
                err_hint = f" — {self._last_error_summary}" if self._last_error_summary else " Check Log Console / ChimeraX Log."
                self._refresh_base_model_status()
                self.prediction_output_label.setText("Predicted output file: Failed/Terminated")
                self._set_status(f"Cached worker exited unexpectedly (exit={exitCode}){err_hint}", level="error")
                self._append_log(f"[Failed] Cached worker exited unexpectedly (exit={exitCode})")
                self._check_and_offer_env_repair_on_error()
            self._user_stopped = False
            self._worker_user_stopped = False
            self._current_stage_prefix = ""
        elif exitCode != 0 and not user_stopped:
            self._worker_status_note = "Background worker exited unexpectedly (restarts on next Run)."
        self._refresh_cache_ui_state()

    def _on_proc_output(self):
        if self._closing or self.proc is None:
            return
        try:
            out = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
            if not out:
                return

            for chunk in out.replace("\r", "\n").split("\n"):
                clean_chunk = chunk.strip()
                if not clean_chunk:
                    continue
                self._process_output_line(clean_chunk)
        except Exception as e:
            self.session.logger.error(f"Error reading process output: {e}")

    def _on_proc_error(self, err):
        if self._closing:
            return
        if self._user_stopped:
            # User clicked STOP -> process kill emits ProcessError.Crashed; do not overwrite warning with red error.
            return
        self.session.logger.error(f"Subprocess encountered QProcess error: {err}")
        self._append_log(f"[ERROR] QProcess error: {err}")
        if hasattr(self, "toggle_log_button") and not self.toggle_log_button.isChecked():
            self.toggle_log_button.setChecked(True)
        self._set_status(f"Process Error ({err}). See expanded Log Console / ChimeraX Log.", level="error")
        self._reset_run_controls()
        if self._active_task_kind == "inference":
            self.prediction_output_label.setText("Predicted output file: Failed to start / error")
        self._active_task_kind = ""

        # Note: finished() is NOT emitted on FailedToStart, so clean up temp dir & proc when NotRunning.
        if self.proc is None or self.proc.state() == _PROC_NOT_RUNNING:
            self._cleanup_temp_dir()
            if self.proc is not None:
                try:
                    self.proc.deleteLater()
                except Exception:
                    pass
                self.proc = None

    def _on_proc_finished(self, exitCode, exitStatus):
        if self._closing:
            self._cleanup_temp_dir()
            return
        # Drain any trailing stdout/stderr buffered in QProcess before evaluating errors/results.
        self._on_proc_output()
        task_kind = self._active_task_kind or "inference"
        dl_res = self._last_download_result
        setup_res = self._last_setup_result
        self._active_task_kind = ""
        self._last_download_result = None
        self._last_setup_result = None
        self._cleanup_temp_dir()

        if exitStatus == _PROC_NORMAL_EXIT and exitCode == 0:
            self._reset_run_controls()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(True)
            if task_kind == "setup_env":
                self._runtime_broken_env = ""
                self._runtime_broken_reason = ""
                py_path = (setup_res or {}).get("python_path", "")
                if (not py_path or not os.path.isfile(py_path)) and self._active_setup_env_dir:
                    py_path = _find_python_in_env_dir(self._active_setup_env_dir) or ""
                if py_path and os.path.isfile(py_path):
                    norm_py = os.path.normpath(py_path)
                    self.python_env = norm_py
                    self.python_env_edit.setText(norm_py)
                    self.settings.setValue("python_env", norm_py)
                # Sync Device & Precision to verified hardware acceleration when real install completed
                # (keep CPU default on macOS because upstream ESM3 MPS kernels can fail)
                if setup_res and not setup_res.get("dry_run"):
                    if setup_res.get("cuda_available"):
                        rec_dev = "cuda"
                        rec_dtype = "bfloat16" if setup_res.get("bf16_supported") else "float32"
                    else:
                        rec_dev = "cpu"
                        rec_dtype = "float32"
                    didx = self.device_combobox.findText(rec_dev)
                    if didx >= 0:
                        self.device_combobox.setCurrentIndex(didx)
                        self.settings.setValue("compute_device", rec_dev)
                    tidx = self.model_dtype_combobox.findText(rec_dtype)
                    if tidx >= 0:
                        self.model_dtype_combobox.setCurrentIndex(tidx)
                        self.settings.setValue("compute_dtype", rec_dtype)
                self._refresh_python_env_status()
                self._update_compute_warning()
                self._refresh_base_model_status()
                self._validate_file_paths()
                torch_ver = (setup_res or {}).get("torch_version", "")
                ver_note = f" (PyTorch {torch_ver})" if torch_ver else ""
                self._set_status(
                    f"Environment setup complete{ver_note}! Ready to run ESM-MSR predictions.",
                    level="success",
                )
                self._append_log(f"[Done] Environment ready -> {py_path or self._active_setup_env_dir}")
            elif task_kind == "download_base":
                bb = normalize_backbone_name((dl_res or {}).get("backbone") or self._resolve_effective_backbone())
                short_name = BASE_MODEL_SPECS.get(bb, {}).get("short_name", bb)
                dl_path = (dl_res or {}).get("path", "")
                self._refresh_base_model_status()
                self._set_status(f"Downloaded {short_name} base weights (ready for inference).", level="success")
                self._append_log(f"[Done] Base model ready -> {dl_path}")
            elif task_kind == "download_lora":
                ckpt_path = (dl_res or {}).get("checkpoint_path", "")
                if ckpt_path and os.path.isfile(ckpt_path):
                    norm_ckpt = os.path.normpath(ckpt_path)
                    self.checkpoint_path = norm_ckpt
                    self.checkpoint_path_edit.setText(norm_ckpt)
                    self.settings.setValue("checkpoint_path", norm_ckpt)
                    self.config_file_edit.clear()
                    self.config_file = ""
                    self.settings.setValue("config_file", "")
                    self._sync_backbone_after_checkpoint_select(norm_ckpt)
                    self._sync_default_lora_alphas()
                    self._refresh_base_model_status()
                    self._validate_file_paths()
                    self._set_status(
                        f"Downloaded & selected LoRA checkpoint: {os.path.basename(ckpt_path)}.",
                        level="success",
                    )
                    self._append_log(f"[Done] Selected downloaded checkpoint -> {ckpt_path}")
                else:
                    self._set_status("HuggingFace LoRA download completed.", level="success")
                    self._append_log("[Done] HuggingFace LoRA download completed.")
            else:
                self._finalize_inference_success(cache_hit=False)
        elif self._user_stopped:
            self._reset_run_controls()
            if task_kind == "inference":
                self._refresh_base_model_status()
                self.prediction_output_label.setText("Predicted output file: Terminated")
                self._set_status("Execution stopped by user.", level="warning")
            elif task_kind == "setup_env":
                self._refresh_python_env_status()
                self._set_status("Environment setup cancelled by user.", level="warning")
            else:
                self._refresh_base_model_status()
                self._set_status("Download cancelled by user.", level="warning")
        else:
            self._reset_run_controls()
            if hasattr(self, "toggle_log_button") and not self.toggle_log_button.isChecked():
                self.toggle_log_button.setChecked(True)
            err_hint = f" — {self._last_error_summary}" if self._last_error_summary else " Check Log Console / ChimeraX Log."
            if task_kind == "inference":
                self._refresh_base_model_status()
                self.prediction_output_label.setText("Predicted output file: Failed/Terminated")
                self._set_status(f"Script error (exit={exitCode}){err_hint}", level="error")
            elif task_kind == "setup_env":
                self._refresh_python_env_status()
                self._set_status(f"Environment setup failed (exit={exitCode}){err_hint}", level="error")
            else:
                self._refresh_base_model_status()
                self._set_status(f"Download failed (exit={exitCode}){err_hint}", level="error")
            self._append_log(f"[Failed] Exit code {exitCode}")

            # Detect contaminated/broken Python environments on import/binary crashes and offer clean setup
            if task_kind in ("inference", "download_base", "download_lora"):
                self._check_and_offer_env_repair_on_error()
        self._user_stopped = False
        self._current_stage_prefix = ""

        if self.proc is not None:
            try:
                self.proc.deleteLater()
            except Exception as e:
                self.session.logger.error(f"Failed cleaning up QProcess: {e}")
            self.proc = None

    # ---------------- Visualization Controls Sync -----------------
    def _set_combobox_item_enabled(self, combo, index, enabled):
        model = combo.model()
        if model is not None and hasattr(model, "item"):
            item = model.item(index)
            if item is not None:
                item.setEnabled(enabled)

    def _apply_csv_capabilities_to_ui(self, parsed):
        """Enable/disable score radios, display modes, and epistasis metric combo based on loaded CSV."""
        self._available_score_cols = set(parsed.available_score_cols)
        self._available_epi_cols = list(parsed.available_epi_cols)
        self._has_singles = bool(parsed.n_singles > 0)
        self._has_doubles = bool((parsed.n_multis_total > 0 or parsed.n_doubles_total > 0) and parsed.available_epi_cols)
        self._has_any_doubles = bool(parsed.n_multis_total > 0 or parsed.n_doubles_total > 0)

        # Update epistasis metric selector availability
        for i in range(self.epi_metric_combo.count()):
            col_key = self.epi_metric_combo.itemData(i)
            available = col_key in self._available_epi_cols
            self._set_combobox_item_enabled(self.epi_metric_combo, i, available)
        if parsed.effective_epi_col:
            idx = self.epi_metric_combo.findData(parsed.effective_epi_col)
            if idx >= 0:
                self.epi_metric_combo.blockSignals(True)
                self.epi_metric_combo.setCurrentIndex(idx)
                self.epi_metric_combo.blockSignals(False)

        # Enable/disable Singles (0), epistasis modes (1, 2), and Top-M Ranked Pairs (3)
        self._set_combobox_item_enabled(self.display_mode_combo, 0, self._has_singles)
        for mode_idx in (1, 2):  # "WT epistasis", "MT epistasis"
            self._set_combobox_item_enabled(self.display_mode_combo, mode_idx, self._has_doubles)
        self._set_combobox_item_enabled(self.display_mode_combo, 3, self._has_any_doubles)

        cur_idx = self.display_mode_combo.currentIndex()
        if (parsed.auto_fallback_mode == "Top-M Ranked Pairs" or (not self._has_singles and cur_idx == 0)) and self._has_any_doubles:
            self.display_mode_combo.blockSignals(True)
            self.display_mode_combo.setCurrentIndex(3)  # Top-M Ranked Pairs
            self.display_mode_combo.blockSignals(False)
        elif (not self._has_doubles or parsed.auto_fallback_mode == "Singles") and cur_idx in (1, 2) and self._has_singles:
            self.display_mode_combo.blockSignals(True)
            self.display_mode_combo.setCurrentIndex(0)  # Singles
            self.display_mode_combo.blockSignals(False)
        elif not self._has_any_doubles and cur_idx == 3 and self._has_singles:
            self.display_mode_combo.blockSignals(True)
            self.display_mode_combo.setCurrentIndex(0)  # Singles
            self.display_mode_combo.blockSignals(False)

        # Sync selected score radio if auto-fallback happened
        if parsed.effective_score_col == "wt_lora_pred":
            self.radio_wt_lora.setChecked(True)
        elif parsed.effective_score_col == "mt_lora_pred":
            self.radio_mt_lora.setChecked(True)
        elif parsed.effective_score_col == "combined_pred":
            self.radio_dual_view.setChecked(True)

        self._on_display_mode_changed()

    def _on_display_mode_changed(self):
        mode = self.display_mode_combo.currentText()
        is_wt_epi = (mode == "WT epistasis")
        is_epi = ("epistasis" in mode.lower())
        is_top_m = (mode == "Top-M Ranked Pairs")

        if hasattr(self, "top_m_group"):
            self.top_m_group.setVisible(is_top_m)

        self.wt_color_edit.setEnabled(not is_wt_epi and not is_top_m)
        self.wt_color_btn.setEnabled(not is_wt_epi and not is_top_m)
        self.wt_style_combo.setEnabled(not is_wt_epi and not is_top_m)
        self.wt_stick_alpha_spinbox.setEnabled(not is_wt_epi and not is_top_m)
        self.wt_hide_checkbox.setEnabled(not is_wt_epi and not is_top_m)

        avail_scores = self._available_score_cols
        has_dual = (avail_scores is None) or ("combined_pred" in avail_scores)
        has_wt = (avail_scores is None) or ("wt_lora_pred" in avail_scores)
        has_mt = (avail_scores is None) or ("mt_lora_pred" in avail_scores)

        if mode == "Singles":
            self.radio_dual_view.setEnabled(has_dual)
            self.radio_wt_lora.setEnabled(has_wt)
            self.radio_mt_lora.setEnabled(has_mt)
            self.radio_dual_view.setToolTip(
                "Uses combined_pred (WT + MT dual-view ensemble)."
                if has_dual else "Unavailable: 'combined_pred' is absent in the loaded CSV (e.g. --skip_reverse)."
            )
            self.radio_wt_lora.setToolTip(
                "Uses wt_lora_pred (additive WT pass)."
                if has_wt else "Unavailable: 'wt_lora_pred' is absent in the loaded CSV."
            )
            self.radio_mt_lora.setToolTip(
                "Uses mt_lora_pred (MT-only pass)."
                if has_mt else "Unavailable: 'mt_lora_pred' is absent in the loaded CSV (e.g. --skip_reverse)."
            )
            self.color_backbone_checkbox.setEnabled(True)
            self.epi_max_edges.setEnabled(False)
            self.display_priority_combo.setEnabled(False)
            self.pair_selection_combo.setEnabled(False)
            self.epi_metric_combo.setEnabled(False)
        elif is_top_m:
            self.radio_dual_view.setEnabled(has_dual)
            self.radio_wt_lora.setEnabled(has_wt)
            self.radio_mt_lora.setEnabled(has_mt)
            self.color_backbone_checkbox.setEnabled(False)
            self.epi_max_edges.setEnabled(False)
            self.display_priority_combo.setEnabled(True)
            self.pair_selection_combo.setEnabled(False)
            self.epi_metric_combo.setEnabled(bool(self._available_epi_cols is None or len(self._available_epi_cols) > 0))
        else:
            if has_dual:
                self.radio_dual_view.setChecked(True)
            self.radio_wt_lora.setEnabled(False)
            self.radio_mt_lora.setEnabled(False)
            self.radio_dual_view.setEnabled(has_dual)
            self.color_backbone_checkbox.setEnabled(is_wt_epi)
            self.epi_max_edges.setEnabled(True)
            self.display_priority_combo.setEnabled(True)
            self.pair_selection_combo.setEnabled(True)
            self.epi_metric_combo.setEnabled(bool(is_epi and (self._available_epi_cols is None or len(self._available_epi_cols) > 0)))

    # ---------------- CSV Loading & Parsing -----------------
    def _get_requested_score_col(self):
        if self.radio_wt_lora.isChecked():
            return "wt_lora_pred"
        if self.radio_mt_lora.isChecked():
            return "mt_lora_pred"
        return "combined_pred"

    def _get_requested_epi_col(self):
        return self.epi_metric_combo.currentData() or "epi_pred"

    def _format_csv_summary(self, parsed):
        fname = os.path.basename(parsed.filepath)
        chains_str = ", ".join(parsed.chains_in_csv) if parsed.chains_in_csv else "?"
        chain_note = f"Chain {parsed.selected_chain}" if parsed.selected_chain else f"Chains: {chains_str}"
        parts = [f"<b>{fname}</b>", chain_note]
        multi_recs = parsed.multi_records or parsed.double_records
        n_multi = len(multi_recs)
        orders = parsed.multi_orders or ([2] if parsed.n_doubles > 0 else [])
        if len(orders) == 1:
            k0 = orders[0]
            multi_noun = "doubles" if k0 == 2 else ("triples" if k0 == 3 else ("quads" if k0 == 4 else f"{k0}-mutants"))
        else:
            multi_noun = "multi-mutants"

        if parsed.n_singles > 0:
            parts.append(f"{parsed.n_singles:,} singles ({parsed.n_positions} pos)")
            if n_multi > 0:
                parts.append(f"{n_multi:,} {multi_noun}")
        elif n_multi > 0:
            n_m_pos = len(
                {
                    (r["chain"], p)
                    for r in multi_recs
                    for p in (r.get("positions") or (r["pos1"], r["pos2"]))
                }
            )
            only_tag = "doubles-only" if orders == [2] else f"{multi_noun}-only"
            parts.append(f"{n_multi:,} {multi_noun} ({n_m_pos} pos, {only_tag})")
        if parsed.is_two_stage_csv:
            parts.append("2-stage")
        if getattr(parsed, "backbone_mutation", ""):
            bb_mode_lbl = "compound vs WT" if getattr(parsed, "backbone_ref", "") == "wt" else "mutated bg"
            parts.append(f"Fixed: {parsed.backbone_mutation} ({bb_mode_lbl})")
        if parsed.score_min is not None and parsed.score_max is not None:
            parts.append(f"range [{parsed.score_min:+.2f}, {parsed.score_max:+.2f}] kcal/mol")
        summary = " | ".join(parts)
        notes = []
        if parsed.auto_fallback_score_col:
            notes.append(f"Score auto-selected: {parsed.effective_score_col}")
        if parsed.auto_fallback_mode == "Top-M Ranked Pairs":
            only_lbl = "doubles-only" if orders == [2] else f"{multi_noun}-only"
            notes.append(f"Mode auto-switched to Top-M Ranked Pairs ({only_lbl} CSV)")
        elif parsed.auto_fallback_mode:
            notes.append(f"Mode auto-switched to {parsed.auto_fallback_mode} (no epistasis doubles in CSV)")
        for w in parsed.warnings:
            if "higher-order" in w.lower():
                notes.append(w)
                break
        if notes:
            summary += f"<br><span style='color:#9a6700;'>{' | '.join(notes)}</span>"
        return summary

    def _load_csv_file(self, filepath):
        self._set_status("Parsing CSV...", level="info")
        parsed = self._parse_csv(filepath)
        if parsed is None:
            return False

        # Only update loaded_csv_path and csv_label AFTER parsing succeeds (or chain mismatch allows quick chain switch)
        if not parsed.ok:
            if not parsed.chain_matched and parsed.chains_in_csv:
                self.loaded_csv_path = filepath
                self.update_viz_button.setEnabled(True)
                self._apply_csv_capabilities_to_ui(parsed)
                chains_str = ", ".join(parsed.chains_in_csv)
                self.csv_label.setText(
                    f"<b>{os.path.basename(filepath)}</b> | "
                    f"<span style='color:#9a6700;'>Selected chain '{parsed.selected_chain}' not in CSV "
                    f"(available: {chains_str}). Switch Chain and click Update Visualization.</span>"
                )
                self._set_status(parsed.error, level="warning")
                return False

            self._report_error("CSV Load Error", parsed.error, popup=True)
            return False

        self.loaded_csv_path = filepath
        self.last_parsed_csv = parsed
        self.csv_label.setText(self._format_csv_summary(parsed))
        self.update_viz_button.setEnabled(True)

        mode = self.display_mode_combo.currentText()
        if mode == "Top-M Ranked Pairs":
            self._apply_top_m_pairs()
        elif mode == "Singles":
            self.current_ranked_pairs = []
            self._apply_singles()
        elif "epistasis" in mode.lower():
            self.current_ranked_pairs = []
            self._apply_epistasis()

        self._populate_results_table()
        self._refresh_export_buttons()
        return True

    def _handle_load_and_visualize(self):
        self.session.logger.info("****** _handle_load_and_visualize called ******")
        w = getattr(self.session.ui, "main_window", None)
        initial_dir, default_filename = "", ""

        candidate = self._get_last_output_candidate()
        if candidate:
            default_filename = candidate
            initial_dir = os.path.dirname(candidate)
        elif self.loaded_csv_path and os.path.isfile(self.loaded_csv_path):
            initial_dir = os.path.dirname(self.loaded_csv_path)

        fp, _ = QFileDialog.getOpenFileName(
            w, "Open Residue Score CSV", default_filename or initial_dir, "CSV Files (*.csv);;All Files (*)"
        )
        if fp:
            self._load_csv_file(fp)
        else:
            self._set_status("CSV loading cancelled.", level="info")

    def _handle_load_last_output(self):
        candidate = self._get_last_output_candidate()
        if not candidate:
            self._report_error(
                "Output CSV Not Found",
                "No completed prediction output CSV exists yet. Run inference or use 'Load CSV'.",
                popup=False,
            )
            return
        self.tabs.setCurrentIndex(1)
        # Re-select the model & chain that produced this output when multiple structures are open.
        # If the source model was closed (or replaced by a different structure reusing its ID), refuse
        # to silently overlay predictions onto an unrelated open structure.
        if self._last_run_model_id and hasattr(self, "viz_model_combobox"):
            self._refresh_models()
            midx = self.viz_model_combobox.findData(self._last_run_model_id)
            source_obj = self._last_run_model_obj
            source_closed = (midx < 0)
            if not source_closed and source_obj is not None:
                if getattr(source_obj, "deleted", False):
                    source_closed = True
                else:
                    live_at_id = next(
                        (m for m in self.session.models.list(type=Structure) if m.id_string == self._last_run_model_id),
                        None,
                    )
                    if live_at_id is not None and live_at_id is not source_obj:
                        source_closed = True
            if source_closed:
                name_hint = f" ({self._last_run_model_name})" if self._last_run_model_name else ""
                self._report_error(
                    "Target Structure Closed",
                    f"The structure #{self._last_run_model_id}{name_hint} used for this prediction is no longer open. "
                    "Reopen it or click 'Load CSV' to visualize this file on another structure.",
                    popup=False,
                )
                return
            if self.viz_model_combobox.currentIndex() != midx:
                self.viz_model_combobox.setCurrentIndex(midx)
            if self._last_run_chain and hasattr(self, "viz_chain_id_combobox"):
                cidx = self.viz_chain_id_combobox.findText(self._last_run_chain)
                if cidx >= 0 and self.viz_chain_id_combobox.currentIndex() != cidx:
                    self.viz_chain_id_combobox.setCurrentIndex(cidx)
        if self._auto_select_top_m_on_load:
            self._auto_select_top_m_on_load = False
            self._set_combobox_item_enabled(self.display_mode_combo, 3, True)
            self.display_mode_combo.setCurrentText("Top-M Ranked Pairs")
        self._load_csv_file(candidate)

    def _update_visualization(self):
        if not self.loaded_csv_path or not os.path.isfile(self.loaded_csv_path):
            self._report_error(
                "No CSV Loaded",
                "No valid CSV file is currently loaded. Click 'Load CSV' first.",
                popup=True,
            )
            return
        self._load_csv_file(self.loaded_csv_path)

    def _parse_csv(self, filepath):
        self.residue_scores_data = {}
        self.all_singles_scores = {}
        self.epistasis_rows = []

        ex_wt = set()
        ex_mt = set()
        if self.exclude_wt_cys_checkbox.isChecked():
            ex_wt.add("C")
        if self.exclude_mut_cys_checkbox.isChecked():
            ex_mt.add("C")
        if self.exclude_wt_pro_checkbox.isChecked():
            ex_wt.add("P")
        if self.exclude_mut_pro_checkbox.isChecked():
            ex_mt.add("P")

        target_chain = self.viz_chain_id_combobox.currentText().strip()
        mode = self.display_mode_combo.currentText()

        parsed = parse_esm_msr_csv(
            filepath=filepath,
            requested_score_col=self._get_requested_score_col(),
            requested_epi_col=self._get_requested_epi_col(),
            mode=mode,
            target_chain=target_chain,
            exclude_wt_aa=ex_wt,
            exclude_mt_aa=ex_mt,
        )

        for w in parsed.warnings:
            self.session.logger.warning(w)

        if not parsed.ok:
            return parsed

        self.residue_scores_data = parsed.residue_scores_data
        self.all_singles_scores = parsed.all_singles_scores
        self.epistasis_rows = parsed.epistasis_rows
        self._apply_csv_capabilities_to_ui(parsed)
        return parsed

    # ---------------- Non-Destructive ChimeraX Rendering Helpers -----------------
    def _get_spec(self, model_id_string, res_keys):
        return get_spec(model_id_string, res_keys)

    def _build_residue_lookup(self, model):
        return build_residue_lookup(model)

    def _set_residue_scores(self, model, score_map):
        set_residue_scores(self.session, model, score_map)
        self._attr_registered = True

    def _clear_epistasis_pbonds(self):
        clear_esm_msr_pbonds(self.session)
        clear_esm_msr_legend_labels(self.session)
        clear_esm_msr_color_key(self.session)

    def _get_or_create_epistasis_pbg(self):
        pbg = self.session.pb_manager.get_group(EPISTASIS_PBG_NAME)
        if getattr(pbg, "id", None) is None:
            self.session.models.add([pbg])
        pbg.dashes = 0
        return pbg

    def _close_generated_clones(self):
        if not self.mutated_model_id_strings:
            return
        existing_ids = {m.id_string for m in self.session.models.list()}
        for mid in list(self.mutated_model_id_strings):
            if mid in existing_ids:
                try:
                    run(self.session, f"close #{mid}")
                except Exception as e:
                    self.session.logger.warning(f"Could not close generated model #{mid}: {e}")
        self.mutated_model_id_strings = []
        self._generated_clone_models.clear()

    def _hide_active_hydrogens(self, wt_model):
        """Scope hydrogen hiding strictly to the active target model and ESM-MSR clones."""
        active_ids = [wt_model.id_string] + list(self.mutated_model_id_strings)
        specs = [f"#{mid}" for mid in active_ids if mid]
        if specs:
            run(self.session, f"hide ({' | '.join(specs)}) & H")

    def _reset_visualization(self):
        """Close generated clones, delete ESM-MSR pbond groups, colorbar key & 2D legend labels, and reset WT appearance."""
        try:
            self._clear_epistasis_pbonds()
            self._close_generated_clones()
            self.current_ranked_pairs = []
            get_session_state(self.session)["pair_clone_map"] = {}
            if hasattr(self, "isolate_pair_button"):
                self.isolate_pair_button.setEnabled(False)

            model_id = self.viz_model_combobox.currentData()
            wt_model = next(
                (m for m in self.session.models.list(type=Structure) if m.id_string == model_id),
                None,
            )
            if wt_model is not None:
                run(self.session, f"show #{wt_model.id_string} models")
                run(self.session, f"color #{wt_model.id_string} white")
                run(self.session, f"transparency #{wt_model.id_string} 0 target ac")
                run(self.session, f"ribbon style #{wt_model.id_string}")
                run(self.session, f"show #{wt_model.id_string} ribbons")
                run(self.session, f"hide #{wt_model.id_string} atoms")
                restore_nmr_sibling_submodels(self.session, wt_model)
            self._refresh_models()
            self._refresh_export_buttons()
            self._set_status("Cleared ESM-MSR clones, pseudobond groups, colorbar key, and 2D legend labels.", level="success")
        except Exception as e:
            self._report_error("Reset Visualization Failed", str(e), popup=False)

    def _get_target_wt_model(self):
        wt_candidates = [
            m for m in self.session.models.list(type=Structure)
            if not self._is_generated_clone(m)
        ]
        model_id = self.viz_model_combobox.currentData()
        wt_model = next((m for m in wt_candidates if m.id_string == model_id), None)
        if not wt_model and wt_candidates:
            wt_model = wt_candidates[0]
        return wt_model

    def _setup_base_wt_model(self):
        self._close_generated_clones()
        wt_model = self._get_target_wt_model()
        if not wt_model:
            return None

        run(self.session, f"show #{wt_model.id_string} models")
        run(self.session, f"color #{wt_model.id_string} white")
        run(self.session, f"transparency #{wt_model.id_string} 0 target ac")
        run(self.session, f"ribbon style #{wt_model.id_string}")
        run(self.session, f"show #{wt_model.id_string} ribbons")
        run(self.session, f"hide #{wt_model.id_string} atoms")
        return wt_model

    def _create_mutated_model(self, wt_model, suffix="viz"):
        def _before():
            self._suppress_model_refresh = True

        def _reg(mut_id):
            if mut_id not in self.mutated_model_id_strings:
                self.mutated_model_id_strings.append(mut_id)

        def _after():
            self._suppress_model_refresh = False

        mut_model = create_mutated_clone(
            self.session,
            wt_model,
            suffix=suffix,
            on_before_open=_before,
            on_registered=_reg,
            on_after_open=_after,
        )
        if mut_model is None:
            return None

        self._generated_clone_models.add(mut_model)
        mut_id = mut_model.id_string.split(".")[0]
        run(self.session, f"color #{mut_id} white")
        run(self.session, f"transparency #{mut_id} 100 target a")
        run(self.session, f"hide #{mut_id} ribbons")
        run(self.session, f"hide #{mut_id} atoms")
        return mut_model

    def _apply_swapaa(self, mutated_model_id, mutated_model, mutation_plan):
        return apply_swapaa(self.session, mutated_model_id, mutated_model, mutation_plan)

    def _apply_nearby(self, wt_model, target_keys, target_spec_bare):
        if not self.show_nearby_checkbox.isChecked() or not target_keys or target_spec_bare == "None":
            return
        if self.nearby_hide_checkbox.isChecked():
            return

        # Preserve user's current selection across our temporary selection queries
        prev_selected = selected_atoms(self.session)
        try:
            dist = self.nearby_distance_spinbox.value()
            wt_mut_spec = self._get_spec(wt_model.id_string, target_keys)

            # Include sidechain atoms for non-GLY residues, and CA for GLY so Glycine mutants still find contacts
            target_sidechains = (
                f"(({target_spec_bare}) & ~@N,CA,C,O,OXT) | (({target_spec_bare}) & :GLY & @CA)"
            )
            candidate_atoms = f"#{wt_model.id_string} & protein & ~({wt_mut_spec})"
            if self.exclude_nearby_backbone_checkbox.isChecked():
                candidate_atoms += " & ~@N,CA,C,O,OXT"

            nearby_atoms_query = f"({target_sidechains}) @<{dist} & {candidate_atoms}"
            run(self.session, f"select {nearby_atoms_query}")

            sel_atoms = selected_atoms(self.session)
            if sel_atoms is None or len(sel_atoms) == 0:
                return

            # 1. Nearby Residue Styling
            run(self.session, "select up")
            res_color = self.nearby_res_color_edit.text().strip() or "grey"
            res_style = self.nearby_res_style_combo.currentText()
            res_alpha = self.nearby_res_alpha_spinbox.value()

            if res_alpha < 100:
                if self.exclude_nearby_backbone_checkbox.isChecked():
                    run(self.session, "show sel & ~@N,C,O,OXT & ~H atoms")
                else:
                    run(self.session, "show sel atoms")
                run(self.session, f"style sel {res_style}")
                if res_style == "stick":
                    run(self.session, "size sel stickRadius 0.25")
                try:
                    run(self.session, f"color sel {res_color} target a")
                except Exception:
                    run(self.session, "color sel grey target a")
                run(self.session, "color sel & ~C byelement target a")
                run(self.session, f"transparency sel {res_alpha} target a")
            else:
                run(self.session, "hide sel atoms")

            # 2. Nearby Atom Styling
            run(self.session, f"select {nearby_atoms_query}")
            if self.exclude_nearby_backbone_checkbox.isChecked():
                run(self.session, "select sel & ~@N,CA,C,O,OXT")

            atom_color = self.nearby_atom_color_edit.text().strip() or "orange"
            atom_style = self.nearby_atom_style_combo.currentText()
            atom_alpha = self.nearby_atom_alpha_spinbox.value()

            if atom_alpha < 100:
                run(self.session, "show sel atoms")
                run(self.session, f"style sel {atom_style}")
                if atom_style == "stick":
                    run(self.session, "size sel stickRadius 0.25")
                try:
                    run(self.session, f"color sel {atom_color} target a")
                except Exception:
                    run(self.session, "color sel orange target a")
                run(self.session, "color sel & ~C byelement target a")
                run(self.session, f"transparency sel {atom_alpha} target ab")
            else:
                run(self.session, "hide sel atoms")
        finally:
            run(self.session, "select clear")
            if prev_selected is not None and len(prev_selected) > 0:
                try:
                    prev_selected.selected = True
                except Exception:
                    pass

    def _resolve_and_apply_styles(self, wt_model, mut_model_ids, mutation_plans):
        all_mutant_keys = set()
        for plan in mutation_plans:
            all_mutant_keys.update(plan.keys())

        wt_color = self.wt_color_edit.text().strip() or "white"
        wt_style = self.wt_style_combo.currentText()
        wt_alpha = self.wt_stick_alpha_spinbox.value()
        wt_hide = self.wt_hide_checkbox.isChecked()

        mut_color = self.mut_color_edit.text().strip()
        mut_style = self.mut_style_combo.currentText()
        mut_alpha = self.mut_stick_alpha_spinbox.value()
        mut_hide = self.mut_hide_checkbox.isChecked()

        mut_specs = []
        for mut_id, plan in zip(mut_model_ids, mutation_plans):
            mutant_keys = set(plan.keys())
            if mutant_keys:
                spec = self._get_spec(mut_id, mutant_keys)
                mut_specs.append(spec)

                if mut_hide or mut_alpha >= 99:
                    run(self.session, f"hide ({spec}) atoms")
                else:
                    run(self.session, f"size ({spec}) stickRadius 0.2")
                    if mut_color:
                        try:
                            run(self.session, f"color ({spec}) {mut_color} target a")
                        except Exception:
                            run(self.session, f"color ({spec}) orange target a")
                    run(self.session, f"color ({spec}) & ~C byelement target a")
                    run(self.session, f"show ({spec}) & ~@N,C,O,OXT & ~H atoms")
                    run(self.session, f"style ({spec}) {mut_style}")
                    run(self.session, f"transparency ({spec}) {mut_alpha} target a")
                    gly_keys = {k for k, aa in plan.items() if str(aa).upper() == "G"}
                    if gly_keys:
                        gly_spec = self._get_spec(mut_id, gly_keys)
                        if gly_spec != "None":
                            run(self.session, f"show ({gly_spec}) & @CA atoms")
                            run(self.session, f"style ({gly_spec}) & @CA sphere")
                            run(self.session, f"size ({gly_spec}) & @CA atomRadius 0.45")
                            run(self.session, f"transparency ({gly_spec}) & @CA {mut_alpha} target a")

        if all_mutant_keys:
            spec = self._get_spec(wt_model.id_string, all_mutant_keys)
            if wt_hide or wt_alpha >= 99:
                run(self.session, f"hide ({spec}) atoms")
            else:
                run(self.session, f"size ({spec}) stickRadius 0.2")
                try:
                    run(self.session, f"color ({spec}) {wt_color} target a")
                except Exception:
                    run(self.session, f"color ({spec}) white target a")
                run(self.session, f"color ({spec}) & ~C byelement target a")
                run(self.session, f"show ({spec}) & ~@N,C,O,OXT & ~H atoms")
                run(self.session, f"style ({spec}) {wt_style}")
                run(self.session, f"transparency ({spec}) {wt_alpha} target a")

        mut_spec_bare = " | ".join(mut_specs) if mut_specs else "None"
        return all_mutant_keys, mut_spec_bare

    @staticmethod
    def _epistasis_row_sites(row):
        """Return tuple of site dicts ``{'pos', 'wt', 'mut', ...}`` for any 2-site or higher-order epistasis row."""
        muts = row.get("mutations")
        if muts:
            return tuple(muts)
        return (
            {
                "pos": row["pos1_key"],
                "wt": str(row["wt1"]).upper(),
                "mut": str(row["mut1"]).upper(),
            },
            {
                "pos": row["pos2_key"],
                "wt": str(row["wt2"]).upper(),
                "mut": str(row["mut2"]).upper(),
            },
        )

    def _draw_epistasis_interaction(
        self, pbg, chain_id, pos_keys, score, max_abs_score, thresh_pos, thresh_neg, model_residues,
        palette_spec=None, vmin=None, vmax=None, drawn_atom_pairs=None,
    ):
        """Draw epistasis pseudobond(s) connecting 2 or more residues (Prim's MST over closest sidechain atoms for k>=3).

        Returns the number of pseudobond edges added.
        """
        if not np.isfinite(score) or len(pos_keys) < 2:
            return 0

        def _candidate_atoms(res):
            sidechain = [a for a in res.atoms if a.name not in ("N", "CA", "C", "O", "OXT") and not a.name.startswith("H")]
            if sidechain:
                return sidechain
            ca = [a for a in res.atoms if a.name == "CA"]
            return ca if ca else list(res.atoms)

        site_atoms = []
        site_coords = []
        for pk in pos_keys:
            res = model_residues.get((chain_id, pk))
            if not res or not res.atoms:
                self.session.logger.warning(
                    f"Skipping missing residue {chain_id}:{format_res_pos(pk)} in epistasis interaction."
                )
                continue
            cand = _candidate_atoms(res)
            if not cand:
                continue
            site_atoms.append(cand)
            site_coords.append(np.array([a.scene_coord for a in cand], dtype=float))

        n_sites = len(site_atoms)
        if n_sites < 2:
            return 0

        # Compute closest heavy-atom pair and distance between every pair of participating sites
        best_pair_cache = {}
        for u in range(n_sites):
            c_u = site_coords[u]
            for v in range(u + 1, n_sites):
                c_v = site_coords[v]
                dists = np.sqrt(np.sum((c_u[:, np.newaxis, :] - c_v[np.newaxis, :, :]) ** 2, axis=2))
                mi = np.unravel_index(np.argmin(dists), dists.shape)
                best_pair_cache[(u, v)] = (float(dists[mi]), site_atoms[u][mi[0]], site_atoms[v][mi[1]])

        if n_sites == 2:
            chosen_edges = [(0, 1)]
        else:
            # Prim's minimum spanning tree over closest sidechain distances gives k-1 uncluttered links
            in_tree = {0}
            chosen_edges = []
            while len(in_tree) < n_sites:
                best_uv = None
                best_d = float("inf")
                for u in in_tree:
                    for v in range(n_sites):
                        if v in in_tree:
                            continue
                        key = (u, v) if u < v else (v, u)
                        d_uv = best_pair_cache[key][0]
                        if d_uv < best_d:
                            best_d = d_uv
                            best_uv = (u, v)
                if best_uv is None:
                    break
                chosen_edges.append(best_uv)
                in_tree.add(best_uv[1])

        rel_thresh = thresh_pos if score > 0 else abs(thresh_neg)
        if max_abs_score <= rel_thresh:
            norm_score = 0.0
        else:
            norm_score = min(1.0, max(0.0, (abs(score) - rel_thresh) / (max_abs_score - rel_thresh)))

        radius_val = 0.05 + (0.35 * norm_score)
        alpha_255 = int(round(255.0 * (0.30 + 0.70 * norm_score)))

        pal = palette_spec or self._get_active_palette()
        lo = float(vmin) if vmin is not None else -max_abs_score
        hi = float(vmax) if vmax is not None else max_abs_score
        t = (score - lo) / max(hi - lo, 1e-6)
        rgba = interpolate_palette_rgba(pal, t, alpha=alpha_255)

        edges_added = 0
        for u, v in chosen_edges:
            key = (u, v) if u < v else (v, u)
            _, a1, a2 = best_pair_cache[key]
            if drawn_atom_pairs is not None:
                edge_id = (id(a1), id(a2)) if id(a1) < id(a2) else (id(a2), id(a1))
                if edge_id in drawn_atom_pairs:
                    continue
                drawn_atom_pairs.add(edge_id)
            pb = pbg.new_pseudobond(a1, a2)
            pb.color = rgba
            pb.radius = radius_val
            pb.shown_when_atoms_hidden = True
            edges_added += 1
        return edges_added

    def _draw_epistasis_line(
        self, pbg, c1, p1_key, c2, p2_key, score, max_abs_score, thresh_pos, thresh_neg, model_residues,
        palette_spec=None, vmin=None, vmax=None,
    ):
        if c1 != c2:
            # Cross-chain fallback preserving original behavior
            if not np.isfinite(score):
                return False
            res1 = model_residues.get((c1, p1_key))
            res2 = model_residues.get((c2, p2_key))
            if not res1 or not res2 or not res1.atoms or not res2.atoms:
                return False
            atoms1 = [a for a in res1.atoms if a.name not in ("N", "CA", "C", "O", "OXT") and not a.name.startswith("H")] or list(res1.atoms)
            atoms2 = [a for a in res2.atoms if a.name not in ("N", "CA", "C", "O", "OXT") and not a.name.startswith("H")] or list(res2.atoms)
            coords1 = np.array([a.scene_coord for a in atoms1])
            coords2 = np.array([a.scene_coord for a in atoms2])
            dists = np.sqrt(np.sum((coords1[:, np.newaxis, :] - coords2[np.newaxis, :, :]) ** 2, axis=2))
            mi = np.unravel_index(np.argmin(dists), dists.shape)
            a1, a2 = atoms1[mi[0]], atoms2[mi[1]]
            rel_thresh = thresh_pos if score > 0 else abs(thresh_neg)
            norm_score = 0.0 if max_abs_score <= rel_thresh else min(1.0, max(0.0, (abs(score) - rel_thresh) / (max_abs_score - rel_thresh)))
            pal = palette_spec or self._get_active_palette()
            lo = float(vmin) if vmin is not None else -max_abs_score
            hi = float(vmax) if vmax is not None else max_abs_score
            rgba = interpolate_palette_rgba(pal, (score - lo) / max(hi - lo, 1e-6), alpha=int(round(255.0 * (0.30 + 0.70 * norm_score))))
            pb = pbg.new_pseudobond(a1, a2)
            pb.color = rgba
            pb.radius = 0.05 + (0.35 * norm_score)
            pb.shown_when_atoms_hidden = True
            return True
        return self._draw_epistasis_interaction(
            pbg, c1, [p1_key, p2_key], score, max_abs_score, thresh_pos, thresh_neg, model_residues,
            palette_spec=palette_spec, vmin=vmin, vmax=vmax,
        ) > 0

    def _apply_transparency_isolation(self, wt_model):
        target_chain = self.viz_chain_id_combobox.currentText().strip()
        alpha_val = self.non_target_alpha_spinbox.value()
        hide_fully = self.hide_non_target_chains_checkbox.isChecked()

        if not target_chain:
            self.session.logger.info("No target chain selected; skipping chain isolation.")
            return

        active_model_ids = [wt_model.id_string] + list(self.mutated_model_id_strings)

        try:
            # Hide sibling NMR submodels (e.g. #1.2..#1.20 when #1.1 is active) without hiding unrelated user models (#2)
            hide_nmr_sibling_submodels(self.session, wt_model, exclude_ids=active_model_ids)

            for m in self.session.models.list(type=Structure):
                if m.id_string in active_model_ids:
                    has_non_target = any(c.chain_id != target_chain for c in m.chains)
                    if has_non_target:
                        non_target_spec = f"#{m.id_string} & ~#{m.id_string}/{target_chain}"
                        if hide_fully or alpha_val >= 99:
                            run(self.session, f"hide {non_target_spec} atoms")
                            run(self.session, f"hide {non_target_spec} ribbons")
                        else:
                            run(self.session, f"show {non_target_spec} ribbons")
                            run(self.session, f"transparency {non_target_spec} {alpha_val} target ac")
        except Exception as e:
            self.session.logger.error(f"ChimeraX command failed in _apply_transparency_isolation: {e}")

    # ---------------- Visualization Subroutines -----------------
    def _apply_top_m_pairs(self):
        try:
            wt_model = self._get_target_wt_model()
            if wt_model is None:
                self._report_error("No Model Open", "Open a protein structure in ChimeraX before visualizing.", popup=True)
                return

            if not self.last_parsed_csv or not (self.last_parsed_csv.multi_records or self.last_parsed_csv.double_records):
                self._report_error(
                    "No Multi-Mutants",
                    "Top-M Ranked Pairs requires multi-mutant rows (doubles or higher-order) in the loaded CSV.",
                    popup=False,
                )
                return

            prev_clones = list(self.mutated_model_id_strings)
            self.mutated_model_id_strings = []
            self._generated_clone_models.clear()

            def _before():
                self._suppress_model_refresh = True

            def _reg(cid):
                if cid not in self.mutated_model_id_strings:
                    self.mutated_model_id_strings.append(cid)

            def _after():
                self._suppress_model_refresh = False
                for m in self.session.models.list(type=Structure):
                    mid = m.id_string
                    if mid in self.mutated_model_id_strings or mid.split(".")[0] in self.mutated_model_id_strings:
                        self._generated_clone_models.add(m)

            res = render_top_m_pairs(
                session=self.session,
                wt_model=wt_model,
                parsed=self.last_parsed_csv,
                top_m=self.top_m_pairs_spinbox.value(),
                sort_by=self.top_m_rank_by_combo.currentData() or "combined_pred",
                priority=self.display_priority_combo.currentText(),
                diverse_positions=self.top_m_disjoint_checkbox.isChecked(),
                connectors=self.top_m_connectors_combo.currentData() or "dashed",
                show_labels_3d=self.top_m_labels_3d_checkbox.isChecked(),
                show_legend_2d=self.top_m_legend_2d_checkbox.isChecked(),
                pub_lighting=self.top_m_pub_lighting_checkbox.isChecked(),
                target_chain=self.viz_chain_id_combobox.currentText().strip(),
                non_target_alpha=self.non_target_alpha_spinbox.value(),
                hide_non_target=self.hide_non_target_chains_checkbox.isChecked(),
                existing_clone_ids=prev_clones,
                on_before_open=_before,
                on_registered=_reg,
                on_after_open=_after,
            )

            if not res.get("ok"):
                self.current_ranked_pairs = []
                self._set_status(res.get("error", "No pairs rendered."), level="warning")
                return

            self.current_ranked_pairs = list(res["pairs"])
            if res.get("matched_positions", 0) == 0:
                self._set_status(
                    f"Warning: 0 pair residues matched structure #{wt_model.id_string} — "
                    "verify that the open structure and Chain match this CSV.",
                    level="warning",
                )
            else:
                self._set_status(
                    f"Top-{len(self.current_ranked_pairs)} Ranked Pairs visualization complete "
                    f"(ranked by {self.top_m_rank_by_combo.currentText()}).",
                    level="success",
                )
        except Exception as e:
            self._report_error("Top-M Pairs Visualization Error", str(e), popup=False)

    def _apply_singles(self):
        try:
            wt_model = self._setup_base_wt_model()
            if wt_model is None:
                self._report_error("No Model Open", "Open a protein structure in ChimeraX before visualizing.", popup=True)
                return

            self._clear_epistasis_pbonds()
            pos_thresh = self.pos_threshold_spinbox.value()
            neg_thresh = self.neg_threshold_spinbox.value()

            mutation_plan = {}
            for (chain, pos_key), (score, tgt_aa) in self.residue_scores_data.items():
                if score >= pos_thresh or score <= neg_thresh:
                    mutation_plan[(chain, pos_key)] = tgt_aa

            mutated_model = self._create_mutated_model(wt_model, "singles_viz")
            if mutated_model is None:
                self._report_error("Clone Error", "Failed to create mutant visualization clone.", popup=False)
                return
            mut_id = mutated_model.id_string.split(".")[0]

            matched_muts = self._apply_swapaa(mut_id, mutated_model, mutation_plan)

            pal = self._get_active_palette()
            scores = [s for s, _ in self.residue_scores_data.values() if np.isfinite(s)]
            vmin, vmax = self._get_score_range_for_values(scores, pal)
            color_range = f"{vmin:.3f},{vmax:.3f}"

            wt_res_lookup = self._build_residue_lookup(wt_model)
            matched_wt_pos = sum(1 for k in self.residue_scores_data if k in wt_res_lookup)
            wt_score_map = {k: score for k, (score, _) in self.residue_scores_data.items()}
            self._set_residue_scores(wt_model, wt_score_map)

            if self.color_backbone_checkbox.isChecked() and self.residue_scores_data:
                chains_present = sorted({c for c, _ in self.residue_scores_data.keys()})
                chain_spec = ",".join(chains_present)
                run(
                    self.session,
                    f"color byattribute r:{SCORE_ATTRIBUTE_NAME} #{wt_model.id_string}/{chain_spec} & backbone "
                    f"palette {pal['chimerax']} range {color_range} key false",
                )

            all_mutant_keys, mut_spec_bare = self._resolve_and_apply_styles(wt_model, [mut_id], [mutation_plan])

            mut_score_map = {}
            for (chain, pos_key), tgt_aa in mutation_plan.items():
                exact_score = self.all_singles_scores.get((chain, pos_key, tgt_aa))
                if exact_score is None:
                    self.session.logger.warning(
                        f"Single mutant score missing for {chain}:{format_res_pos(pos_key)}->{tgt_aa}. Defaulting to 0.0."
                    )
                    exact_score = 0.0
                mut_score_map[(chain, pos_key)] = exact_score
            self._set_residue_scores(mutated_model, mut_score_map)

            if not self.mut_color_edit.text().strip() and not self.mut_hide_checkbox.isChecked():
                mut_spec = self._get_spec(mut_id, mutation_plan.keys())
                if mut_spec != "None":
                    run(
                        self.session,
                        f"color byattribute r:{SCORE_ATTRIBUTE_NAME} ({mut_spec}) "
                        f"palette {pal['chimerax']} range {color_range} key false target a",
                    )
                    run(self.session, f"color ({mut_spec}) & ~C byelement target a")

            try:
                run(self.session, build_key_command(pal, vmin, vmax))
            except Exception as e:
                self.session.logger.warning(f"Failed to draw colorbar key: {e}")

            self._apply_nearby(wt_model, all_mutant_keys, mut_spec_bare)
            self._apply_transparency_isolation(wt_model)
            self._hide_active_hydrogens(wt_model)
            if self.residue_scores_data and matched_wt_pos == 0:
                self._set_status(
                    f"Warning: 0 of {len(self.residue_scores_data)} CSV position(s) matched structure "
                    f"#{wt_model.id_string} — verify that the open PDB and Chain match this CSV.",
                    level="warning",
                )
            elif len(mutation_plan) > 0 and matched_muts == 0:
                self._set_status(
                    f"Warning: 0 of {len(mutation_plan)} threshold-passing mutation(s) matched structure "
                    f"#{wt_model.id_string} — check Target Model and Chain.",
                    level="warning",
                )
            elif len(mutation_plan) == 0:
                self._set_status(
                    f"Singles backbone updated (0 mutations passed current Pos/Neg thresholds, {pal['label']}).",
                    level="warning",
                )
            else:
                self._set_status(
                    f"Singles visualization complete ({matched_muts} displayed mutation(s), {pal['label']}).",
                    level="success",
                )
        except Exception as e:
            self._report_error("Visualization Error", str(e), popup=False)

    def _apply_epistasis(self):
        try:
            wt_model = self._setup_base_wt_model()
            if wt_model is None:
                self._report_error("No Model Open", "Open a protein structure in ChimeraX before visualizing.", popup=True)
                return

            self._clear_epistasis_pbonds()
            rows = self.epistasis_rows
            if not rows:
                self._report_error(
                    "No Epistasis Data",
                    "No valid multi-mutant epistasis rows are loaded for this chain.",
                    popup=False,
                )
                return

            is_wt_epi = (self.display_mode_combo.currentText() == "WT epistasis")
            if is_wt_epi:
                rows = [
                    r for r in rows
                    if all(
                        (s["wt"] != "A" and s["mut"] == "A") or (s["wt"] == "A" and s["mut"] == "G")
                        for s in self._epistasis_row_sites(r)
                    )
                ]
                if not rows:
                    self._set_status(
                        "WT Epistasis requires Ala/Gly multi-mutant truncations (X->A or A->G at every site); none found.",
                        level="warning",
                    )
                    return

            metric_target = self.pair_selection_combo.currentText()
            sort_col = "combined_pred" if metric_target == "Stability" else "dddg_pred"

            pos_thresh = self.pos_threshold_spinbox.value()
            neg_thresh = self.neg_threshold_spinbox.value()
            filtered_rows = [
                r for r in rows
                if float(r[sort_col]) >= pos_thresh or float(r[sort_col]) <= neg_thresh
            ]

            if not filtered_rows:
                self._set_status(
                    f"No multi-mutant interactions found outside thresholds using {metric_target}.",
                    level="warning",
                )
                return

            priority = self.display_priority_combo.currentText()
            if priority == "High score":
                sorted_rows = sorted(filtered_rows, key=lambda r: float(r[sort_col]), reverse=True)
            elif priority == "Low score":
                sorted_rows = sorted(filtered_rows, key=lambda r: float(r[sort_col]))
            else:
                sorted_rows = sorted(filtered_rows, key=lambda r: abs(float(r[sort_col])), reverse=True)

            pal = self._get_active_palette()
            epi_vals = np.array([float(r["dddg_pred"]) for r in sorted_rows], dtype=float)
            epi_vmin, epi_vmax = self._get_score_range_for_values(epi_vals, pal)
            max_abs_epi = max(abs(epi_vmin), abs(epi_vmax), 0.01)

            scores = [s for s, _ in self.residue_scores_data.values() if np.isfinite(s)]
            add_vmin, add_vmax = self._get_score_range_for_values(scores, pal)
            color_range = f"{add_vmin:.3f},{add_vmax:.3f}"

            wt_score_map = {k: score for k, (score, _) in self.residue_scores_data.items()}
            self._set_residue_scores(wt_model, wt_score_map)

            max_edges = self.epi_max_edges.value()
            fixed_bb_pos = (
                set(self.last_parsed_csv.backbone_positions)
                if (
                    self.last_parsed_csv is not None
                    and getattr(self.last_parsed_csv, "backbone_ref", "") == "wt"
                    and getattr(self.last_parsed_csv, "backbone_positions", ())
                )
                else set()
            )
            drawn_count = 0
            drawn_edges = 0
            has_higher_order_drawn = False

            if is_wt_epi:
                participating_positions = set()
                interactions_to_draw = []
                connection_counts = defaultdict(int)
                seen_site_sets = set()
                mutation_plan = {}

                for row in sorted_rows:
                    c = str(row["chain_id"]).strip()
                    sites = self._epistasis_row_sites(row)
                    if len(sites) < 2:
                        continue
                    epi_score = float(row["dddg_pred"])
                    site_set_key = tuple(sorted((c, s["pos"]) for s in sites))
                    if site_set_key in seen_site_sets:
                        continue
                    counted_sites = [s for s in sites if s["pos"] not in fixed_bb_pos] if fixed_bb_pos else list(sites)
                    if not counted_sites:
                        counted_sites = list(sites)
                    if any(connection_counts[(c, s["pos"])] >= max_edges for s in counted_sites):
                        continue

                    seen_site_sets.add(site_set_key)
                    pos_keys = []
                    for s in counted_sites:
                        connection_counts[(c, s["pos"])] += 1
                    for s in sites:
                        pk = s["pos"]
                        participating_positions.add((c, pk))
                        mutation_plan[(c, pk)] = str(s["mut"]).upper()
                        pos_keys.append(pk)
                    interactions_to_draw.append((c, pos_keys, epi_score))

                if (
                    self.color_backbone_checkbox.isEnabled()
                    and self.color_backbone_checkbox.isChecked()
                    and self.residue_scores_data
                ):
                    chains_present = sorted({c for c, _ in self.residue_scores_data.keys()})
                    chain_spec = ",".join(chains_present)
                    run(
                        self.session,
                        f"color byattribute r:{SCORE_ATTRIBUTE_NAME} #{wt_model.id_string}/{chain_spec} & backbone "
                        f"palette {pal['chimerax']} range {color_range} key false",
                    )

                spec = self._get_spec(wt_model.id_string, participating_positions)
                if spec != "None":
                    epi_wt_scores = {}
                    for chain, pos_key in participating_positions:
                        tgt_aa = mutation_plan[(chain, pos_key)]
                        exact_score = self.all_singles_scores.get((chain, pos_key, tgt_aa))
                        if exact_score is None:
                            self.session.logger.warning(
                                f"Single Ala/Gly score missing for {chain}:{format_res_pos(pos_key)}. Defaulting to 0.0."
                            )
                            exact_score = 0.0
                        epi_wt_scores[(chain, pos_key)] = exact_score
                    self._set_residue_scores(wt_model, epi_wt_scores)

                    mut_color = self.mut_color_edit.text().strip()
                    mut_style = self.mut_style_combo.currentText()
                    mut_alpha = self.mut_stick_alpha_spinbox.value()
                    mut_hide = self.mut_hide_checkbox.isChecked()

                    if mut_hide or mut_alpha >= 99:
                        run(self.session, f"hide ({spec}) atoms")
                    else:
                        run(self.session, f"size ({spec}) stickRadius 0.2")
                        if mut_color:
                            try:
                                run(self.session, f"color ({spec}) {mut_color} target a")
                            except Exception:
                                run(self.session, f"color ({spec}) orange target a")
                        else:
                            run(
                                self.session,
                                f"color byattribute r:{SCORE_ATTRIBUTE_NAME} ({spec}) "
                                f"palette {pal['chimerax']} range {color_range} key false target a",
                            )
                        run(self.session, f"color ({spec}) & ~C byelement target a")
                        run(self.session, f"show ({spec}) & ~@N,C,O,OXT & ~H atoms")
                        run(self.session, f"style ({spec}) {mut_style}")
                        run(self.session, f"transparency ({spec}) {mut_alpha} target a")

                self._apply_nearby(wt_model, participating_positions, spec)

                if interactions_to_draw:
                    pbg = self._get_or_create_epistasis_pbg()
                    wt_residues = self._build_residue_lookup(wt_model)
                    drawn_atom_pairs = set()
                    for c, pos_keys, score in interactions_to_draw:
                        n_added = self._draw_epistasis_interaction(
                            pbg, c, pos_keys, score, max_abs_epi, pos_thresh, neg_thresh, wt_residues,
                            palette_spec=pal, vmin=epi_vmin, vmax=epi_vmax, drawn_atom_pairs=drawn_atom_pairs,
                        )
                        if n_added > 0:
                            drawn_count += 1
                            drawn_edges += n_added
                            if len(pos_keys) >= 3:
                                has_higher_order_drawn = True
                num_layers = 1
            else:
                layers = []
                interactions_to_draw = []
                connection_counts = defaultdict(int)
                seen_site_sets = set()

                for row in sorted_rows:
                    c = str(row["chain_id"]).strip()
                    sites = self._epistasis_row_sites(row)
                    if len(sites) < 2:
                        continue
                    epi_score = float(row["dddg_pred"])
                    site_set_key = tuple(sorted((c, s["pos"]) for s in sites))
                    if site_set_key in seen_site_sets:
                        continue
                    counted_sites = [s for s in sites if s["pos"] not in fixed_bb_pos] if fixed_bb_pos else list(sites)
                    if not counted_sites:
                        counted_sites = list(sites)
                    if any(connection_counts[(c, s["pos"])] >= max_edges for s in counted_sites):
                        continue

                    site_muts = [(s["pos"], str(s["mut"]).upper()) for s in sites]
                    assigned_layer = -1
                    for i, layer in enumerate(layers):
                        if all(layer.get((c, pk), mt) == mt for pk, mt in site_muts):
                            assigned_layer = i
                            break
                    if assigned_layer == -1:
                        assigned_layer = len(layers)
                        layers.append({})

                    pos_keys = []
                    for s in counted_sites:
                        connection_counts[(c, s["pos"])] += 1
                    for pk, mt in site_muts:
                        layers[assigned_layer][(c, pk)] = mt
                        pos_keys.append(pk)

                    seen_site_sets.add(site_set_key)
                    interactions_to_draw.append((c, pos_keys, epi_score, assigned_layer))

                mutated_models_objs = []
                for i, layer in enumerate(layers):
                    mut_model = self._create_mutated_model(wt_model, f"epi_layer_{i}")
                    if mut_model is None:
                        continue
                    mut_id = mut_model.id_string.split(".")[0]
                    self._apply_swapaa(mut_id, mut_model, layer)
                    mutated_models_objs.append(mut_model)

                if (
                    self.color_backbone_checkbox.isEnabled()
                    and self.color_backbone_checkbox.isChecked()
                    and self.residue_scores_data
                ):
                    chains_present = sorted({c for c, _ in self.residue_scores_data.keys()})
                    chain_spec = ",".join(chains_present)
                    run(
                        self.session,
                        f"color byattribute r:{SCORE_ATTRIBUTE_NAME} #{wt_model.id_string}/{chain_spec} & backbone "
                        f"palette {pal['chimerax']} range {color_range} key false",
                    )

                all_mutant_keys, mut_spec_bare = self._resolve_and_apply_styles(
                    wt_model, self.mutated_model_id_strings, layers
                )

                for i, (mut_model, plan) in enumerate(zip(mutated_models_objs, layers)):
                    if not plan:
                        continue
                    mut_id = self.mutated_model_id_strings[i]
                    layer_scores = {}
                    for (chain, pos_key), tgt_aa in plan.items():
                        exact_score = self.all_singles_scores.get((chain, pos_key, tgt_aa))
                        if exact_score is None:
                            if pos_key not in fixed_bb_pos:
                                self.session.logger.warning(
                                    f"Single mutant score missing for {chain}:{format_res_pos(pos_key)}->{tgt_aa}. Defaulting to 0.0."
                                )
                            exact_score = 0.0
                        layer_scores[(chain, pos_key)] = exact_score
                    self._set_residue_scores(mut_model, layer_scores)

                    if not self.mut_color_edit.text().strip() and not self.mut_hide_checkbox.isChecked():
                        mut_spec = self._get_spec(mut_id, plan.keys())
                        if mut_spec != "None":
                            if self.all_singles_scores:
                                run(
                                    self.session,
                                    f"color byattribute r:{SCORE_ATTRIBUTE_NAME} ({mut_spec}) "
                                    f"palette {pal['chimerax']} range {color_range} key false target a",
                                )
                            else:
                                run(self.session, f"color ({mut_spec}) #0072B2 target a")
                            run(self.session, f"color ({mut_spec}) & ~C byelement target a")

                self._apply_nearby(wt_model, all_mutant_keys, mut_spec_bare)

                if interactions_to_draw:
                    pbg = self._get_or_create_epistasis_pbg()
                    layer_res_lookups = [self._build_residue_lookup(m) for m in mutated_models_objs]
                    drawn_atom_pairs = set()
                    for c, pos_keys, score, layer_idx in interactions_to_draw:
                        if layer_idx < len(layer_res_lookups):
                            n_added = self._draw_epistasis_interaction(
                                pbg,
                                c, pos_keys,
                                score, max_abs_epi, pos_thresh, neg_thresh,
                                layer_res_lookups[layer_idx],
                                palette_spec=pal, vmin=epi_vmin, vmax=epi_vmax,
                                drawn_atom_pairs=drawn_atom_pairs,
                            )
                            if n_added > 0:
                                drawn_count += 1
                                drawn_edges += n_added
                                if len(pos_keys) >= 3:
                                    has_higher_order_drawn = True
                num_layers = len(layers)

            try:
                run(self.session, build_key_command(pal, epi_vmin, epi_vmax))
            except Exception as e:
                self.session.logger.warning(f"Failed to draw epistasis colorbar key: {e}")

            self._apply_transparency_isolation(wt_model)
            self._hide_active_hydrogens(wt_model)
            if drawn_count == 0 and interactions_to_draw:
                self._set_status(
                    f"Warning: 0 of {len(interactions_to_draw)} epistasis interaction(s) matched structure "
                    f"#{wt_model.id_string} — verify that the open PDB and Chain match this CSV.",
                    level="warning",
                )
            elif has_higher_order_drawn:
                self._set_status(
                    f"Epistasis visualization complete ({drawn_count} interaction(s) [{drawn_edges} MST edge(s)] across {num_layers} layer(s)).",
                    level="success",
                )
            else:
                self._set_status(
                    f"Epistasis visualization complete ({drawn_count} interaction(s) across {num_layers} layer(s)).",
                    level="success",
                )
        except Exception as e:
            self._report_error("Epistasis Visualization Error", str(e), popup=False)
