# vim: set expandtab shiftwidth=4 softtabstop=4:
"""Pure-Python/NumPy parsing, palette, environment discovery, and ranking helpers for ChimeraX-ESM-MSR."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import glob
import importlib.metadata
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

# Anchored PDB mutation token: WT amino acid, optional negative sign + digits, optional insertion code, MT amino acid.
MUT_TOKEN_RE = re.compile(r"^([A-Za-z])(-?\d+)([A-Za-z]?)([A-Za-z])$")
TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")

SCORE_COLUMNS = ("combined_pred", "wt_lora_pred", "mt_lora_pred")
EPISTASIS_COLUMNS = ("epi_pred", "combined_dddg_pred")

PosKey = Tuple[int, str]
ResKey = Tuple[str, PosKey]

# ---------------------------------------------------------------------------
# Color palettes (verified zero-network in ChimeraX 1.11.1)
# Convention: low/negative (destabilizing) -> left stop; high/positive (stabilizing) -> right stop.
# ---------------------------------------------------------------------------

DEFAULT_PALETTE_KEY = "purple_white_green"

COLOR_PALETTES: Dict[str, Dict[str, Any]] = {
    "purple_white_green": {
        "key": "purple_white_green",
        "label": "Purple\u2013White\u2013Green (PRGn, Colorblind-Safe)",
        "chimerax": "#762a83:#f7f7f7:#1b7837",
        "mpl": "PRGn",
        "diverging": True,
        "stops": ("#762a83", "#f7f7f7", "#1b7837"),
    },
    "blue_white_red": {
        "key": "blue_white_red",
        "label": "Blue\u2013White\u2013Red (Classic)",
        "chimerax": "blue:white:red",
        "mpl": "RdBu_r",
        "diverging": True,
        "stops": ("blue", "white", "red"),
    },
    "brown_white_teal": {
        "key": "brown_white_teal",
        "label": "Brown\u2013White\u2013Teal (BrBG, Colorblind-Safe)",
        "chimerax": "#8c510a:#f5f5f5:#01665e",
        "mpl": "BrBG",
        "diverging": True,
        "stops": ("#8c510a", "#f5f5f5", "#01665e"),
    },
    "viridis": {
        "key": "viridis",
        "label": "Viridis (Perceptually Uniform)",
        "chimerax": "#440154:#3b528b:#21918c:#5ec962:#fde725",
        "mpl": "viridis",
        "diverging": False,
        "stops": ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"),
    },
    "cividis": {
        "key": "cividis",
        "label": "Cividis (Colorblind-Safe Sequential)",
        "chimerax": "#00204c:#414d6b:#7c7b78:#bcaf6f:#ffea46",
        "mpl": "cividis",
        "diverging": False,
        "stops": ("#00204c", "#414d6b", "#7c7b78", "#bcaf6f", "#ffea46"),
    },
}

# 12 high-contrast colorblind-friendly categorical colors starting with Okabe-Ito.
CATEGORICAL_PAIR_PALETTE: Tuple[str, ...] = (
    "#0072B2",  # Blue (Okabe-Ito)
    "#D55E00",  # Vermilion (Okabe-Ito)
    "#009E73",  # Bluish green (Okabe-Ito)
    "#CC79A7",  # Reddish purple (Okabe-Ito)
    "#E69F00",  # Orange (Okabe-Ito)
    "#56B4E9",  # Sky blue (Okabe-Ito)
    "#332288",  # Indigo (Tol)
    "#882255",  # Wine (Tol)
    "#44AA99",  # Teal (Tol)
    "#AA4499",  # Purple (Tol)
    "#117733",  # Green (Tol)
    "#999933",  # Olive (Tol)
)


def get_color_palette(palette_key: Optional[str] = None) -> Dict[str, Any]:
    """Return a palette spec dict from COLOR_PALETTES, falling back to purple_white_green."""
    if not palette_key:
        return COLOR_PALETTES[DEFAULT_PALETTE_KEY]
    key = str(palette_key).strip().lower()
    if key in COLOR_PALETTES:
        return COLOR_PALETTES[key]
    for spec in COLOR_PALETTES.values():
        if spec["label"].lower() == key or spec["mpl"].lower() == key:
            return spec
    return COLOR_PALETTES[DEFAULT_PALETTE_KEY]


def get_pair_color(rank_idx: int) -> str:
    """Return a high-contrast categorical hex color for a 0-based pair index."""
    return CATEGORICAL_PAIR_PALETTE[int(rank_idx) % len(CATEGORICAL_PAIR_PALETTE)]


def normalize_icode(icode: Optional[str]) -> str:
    """Normalize a PDB insertion code to '' or uppercase single letter."""
    if not icode:
        return ""
    return str(icode).strip().upper()


def format_res_pos(pos_key) -> str:
    """Format a residue position key (int, str) or int for ChimeraX specs (e.g. -2, 15, 15A)."""
    if isinstance(pos_key, tuple):
        num, icode = pos_key
        ic = normalize_icode(icode)
        return f"{int(num)}{ic}"
    return str(pos_key)


_COMB_POS_TOKEN_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def parse_combinatorial_positions(spec: str) -> Tuple[List[str], List[str]]:
    """Parse comma/whitespace-separated PDB residue positions for Mode 4 combinatorial screening.

    Returns ``(valid_normalized_positions, invalid_tokens)`` with duplicates removed
    while preserving input order. Supports negative residue numbers and insertion codes.
    """
    raw = str(spec or "").strip()
    if not raw:
        return [], []
    valid: List[str] = []
    invalid: List[str] = []
    seen: Set[str] = set()
    for tok in re.split(r"[\s,;]+", raw):
        t = tok.strip()
        if not t:
            continue
        m = _COMB_POS_TOKEN_RE.match(t)
        if not m:
            invalid.append(t)
            continue
        norm = f"{int(m.group(1))}{m.group(2).upper()}"
        if norm not in seen:
            seen.add(norm)
            valid.append(norm)
    return valid, invalid


def combinatorial_space_size(
    n_pos: int,
    max_mutations: Optional[int] = None,
    mut_counts_per_pos: Optional[Sequence[int]] = None,
) -> int:
    """Exact count of non-WT combinations across Hamming orders ``1..min(n_pos, max_mutations)``."""
    n = int(n_pos)
    if n <= 0:
        return 0
    m_max = n if (max_mutations is None or int(max_mutations) <= 0) else min(int(max_mutations), n)
    if m_max <= 0:
        return 0
    if mut_counts_per_pos is not None:
        counts = [max(0, int(c)) for c in mut_counts_per_pos]
        if len(counts) != n:
            raise ValueError(f"mut_counts_per_pos length ({len(counts)}) must match n_pos ({n}).")
    else:
        counts = [19] * n
    dp = [0] * (m_max + 1)
    dp[0] = 1
    for c in counts:
        for m in range(m_max, 0, -1):
            dp[m] += dp[m - 1] * c
    return int(sum(dp[1:]))


def parse_mut_string(m_str) -> List[dict]:
    """Parse a ':'-delimited PDB mutation string into structured token dicts.

    Supports negative residue numbers (e.g. 'G-2A') and insertion codes (e.g. 'A15AC').
    Returns an empty list if the string is empty/NaN or if ANY token is malformed so
    a corrupted double mutant is never silently downgraded into a single mutant.
    """
    if m_str is None or (isinstance(m_str, float) and np.isnan(m_str)):
        return []
    raw = str(m_str).strip()
    if not raw or raw.lower() == "nan":
        return []

    tokens = raw.split(":")
    muts: List[dict] = []
    for token in tokens:
        t = token.strip()
        if not t:
            return []
        match = MUT_TOKEN_RE.match(t)
        if not match:
            return []
        wt, num_str, icode, mt = match.groups()
        num = int(num_str)
        ic = normalize_icode(icode)
        muts.append({
            "wt": wt.upper(),
            "pos": num,
            "icode": ic,
            "pos_key": (num, ic),
            "mut": mt.upper(),
        })
    return muts


_CANONICAL_AA_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")


def parse_backbone_mutations(spec: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse pre-specified PDB-numbered backbone mutations (e.g. ``'A12C:D15E'`` or ``'G-2A, A15AC'``).

    Accepts ``:``, ``,``, ``;``, or whitespace as delimiters. Validates canonical 20 amino acids,
    non-synonymous substitutions (``wt != mut``), and unique residue positions.
    Returns ``(parsed_tokens, error_messages)``.
    """
    raw = str(spec or "").strip()
    if not raw:
        return [], []
    parsed: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_pos: Dict[PosKey, str] = {}
    for tok in re.split(r"[:,\s;]+", raw):
        t = tok.strip()
        if not t:
            continue
        m = MUT_TOKEN_RE.match(t)
        if not m:
            errors.append(
                f"Invalid mutation '{t}' (expected PDB format like A12C, G-2A, or A15AC)."
            )
            continue
        wt, num_str, icode, mt = m.groups()
        wt_u = wt.upper()
        mt_u = mt.upper()
        if wt_u not in _CANONICAL_AA_SET or mt_u not in _CANONICAL_AA_SET:
            errors.append(
                f"Non-standard amino acid in '{t}' (expected 20 standard 1-letter amino acids)."
            )
            continue
        if wt_u == mt_u:
            errors.append(f"Synonymous backbone mutation '{t}' has identical WT and mutant residue '{wt_u}'.")
            continue
        num = int(num_str)
        ic = normalize_icode(icode)
        pos_key = (num, ic)
        pos_str = format_res_pos(pos_key)
        mut_str = f"{wt_u}{pos_str}{mt_u}"
        if pos_key in seen_pos:
            errors.append(
                f"Duplicate backbone mutation position {pos_str} ('{mut_str}' conflicts with '{seen_pos[pos_key]}')."
            )
            continue
        seen_pos[pos_key] = mut_str
        parsed.append({
            "wt": wt_u,
            "pos": num,
            "icode": ic,
            "pos_key": pos_key,
            "pos_str": pos_str,
            "mut": mt_u,
            "mut_str": mut_str,
        })
    return parsed, errors


def format_backbone_mutations(tokens: Sequence[Dict[str, Any]]) -> str:
    """Format parsed backbone mutation tokens into canonical ``':'``-delimited PDB notation."""
    return ":".join(str(t["mut_str"]) for t in tokens)


def deduplicate_header_case_insensitive(
    raw_headers: Sequence[str],
) -> Tuple[List[str], List[int], List[str]]:
    """Safely normalize CSV header names to lowercase stripped strings.

    If case-duplicate columns exist (e.g. both 'CHAIN' and 'chain'), keeps the exact
    lowercase match when present (otherwise the first occurrence) so each normalized
    column name maps uniquely to one column index.
    """
    chosen_indices: Dict[str, int] = {}
    chosen_is_exact: Dict[str, bool] = {}
    duplicate_names: List[str] = []

    for idx, raw_col in enumerate(raw_headers):
        raw_str = str(raw_col)
        stripped = raw_str.strip()
        norm = stripped.lower()
        is_exact = (stripped == norm)

        if norm not in chosen_indices:
            chosen_indices[norm] = idx
            chosen_is_exact[norm] = is_exact
        else:
            if norm not in duplicate_names:
                duplicate_names.append(norm)
            if is_exact and not chosen_is_exact[norm]:
                chosen_indices[norm] = idx
                chosen_is_exact[norm] = True

    ordered_pairs = sorted(chosen_indices.items(), key=lambda kv: kv[1])
    new_names = [name for name, _ in ordered_pairs]
    keep_idx = [idx for _, idx in ordered_pairs]
    return new_names, keep_idx, duplicate_names


def _to_float_array(values: Sequence[str]) -> np.ndarray:
    """Convert raw CSV string cells into a float64 NumPy array (invalid/empty -> NaN)."""
    out = np.empty(len(values), dtype=float)
    for i, raw in enumerate(values):
        s = raw.strip() if isinstance(raw, str) else ""
        if not s:
            out[i] = np.nan
            continue
        try:
            out[i] = float(s)
        except ValueError:
            out[i] = np.nan
    return out


def _read_csv_columns(filepath: str) -> Tuple[Dict[str, List[str]], int, List[str]]:
    """Read a CSV file into deduplicated lowercase column lists using stdlib csv."""
    with open(filepath, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header: Optional[List[str]] = None
        for row in reader:
            if row and any(cell.strip() for cell in row):
                header = row
                break
        if header is None:
            return {}, 0, []

        col_names, keep_idx, dup_cols = deduplicate_header_case_insensitive(header)
        cols: Dict[str, List[str]] = {name: [] for name in col_names}
        col_lists = [cols[name] for name in col_names]
        n_rows = 0
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            row_len = len(row)
            for idx, col_list in zip(keep_idx, col_lists):
                col_list.append(row[idx] if idx < row_len else "")
            n_rows += 1
        return cols, n_rows, dup_cols


def resolve_user_path(path_str: str, base_repo_path: str = "") -> str:
    """Resolve a user-supplied path; relative paths resolve against base_repo_path when set."""
    cleaned = (path_str or "").strip()
    if not cleaned:
        return ""
    expanded = os.path.expanduser(cleaned)
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    if base_repo_path and base_repo_path.strip():
        base = os.path.expanduser(base_repo_path.strip())
        return os.path.normpath(os.path.abspath(os.path.join(base, expanded)))
    return os.path.normpath(os.path.abspath(expanded))


def is_os_stub_python(exe_path: str, system_name: Optional[str] = None) -> bool:
    """Return True if ``exe_path`` is a known OS shim/stub that pops up an installer when executed.

    Specifically catches:
      - macOS Apple Command Line Developer Tools stubs (``/usr/bin/python``, ``/usr/bin/python3``,
        ``/usr/bin/python3.*``, ``/usr/bin/pythonw*``), which trigger an OS modal dialog when
        Xcode CLT is not installed (and even when installed only provide legacy Python 3.9).
      - Windows Microsoft Store app execution aliases under ``\\Microsoft\\WindowsApps\\``.
    """
    raw = (exe_path or "").strip()
    if not raw:
        return False
    sys_name = system_name or platform.system()

    if sys_name == "Darwin":
        paths_to_check = [raw]
        try:
            norm = os.path.normpath(raw)
            if os.path.exists(norm):
                paths_to_check.append(os.path.realpath(norm))
        except OSError:
            pass
        for p in paths_to_check:
            posix = p.replace("\\", "/")
            # Collapse duplicate slashes while preserving leading /
            while "//" in posix:
                posix = posix.replace("//", "/")
            parent, base = os.path.split(posix.rstrip("/"))
            if parent.lower() == "/usr/bin" and base.lower().startswith("python"):
                return True
        return False

    if sys_name == "Windows":
        win = raw.replace("/", "\\").lower()
        base = win.rsplit("\\", 1)[-1]
        if "\\microsoft\\windowsapps\\" in win and base.startswith("python"):
            return True
        return False

    return False


def resolve_python_command(
    env_spec: str,
    base_repo_path: str = "",
    system_name: Optional[str] = None,
) -> Tuple[Optional[str], List[str], Optional[str]]:
    """Resolve Python Env setting into (program, base_args, error_message).

    Accepts:
      1. Direct path to a python executable file (checked first).
      2. Path to a venv or conda environment directory.
      3. Conda environment name (invoked via 'conda run --no-capture-output -n <name> python -u').
      4. Empty string -> non-stub system 'python' (or 'python3') with '-u'.
    Always preserves '-u' for unbuffered stdout streaming.
    """
    cleaned = (env_spec or "").strip()
    if not cleaned:
        py = None
        for name in ("python3.11", "python3.12", "python", "python3"):
            cand = shutil.which(name)
            if cand and not is_os_stub_python(cand, system_name=system_name):
                py = cand
                break
        if not py:
            return None, [], "No Python Env specified and no compatible non-stub Python was found on PATH."
        return py, ["-u"], None

    expanded = os.path.expanduser(cleaned)
    candidate_paths = [expanded]
    if not os.path.isabs(expanded) and base_repo_path and base_repo_path.strip():
        candidate_paths.append(os.path.join(os.path.expanduser(base_repo_path.strip()), expanded))

    # 1. Direct path to executable file
    for cand in candidate_paths:
        if os.path.isfile(cand):
            return os.path.normpath(os.path.abspath(cand)), ["-u"], None

    # 2. Directory containing a Python environment
    for cand in candidate_paths:
        if os.path.isdir(cand):
            exe_candidates = [
                os.path.join(cand, "python.exe"),
                os.path.join(cand, "Scripts", "python.exe"),
                os.path.join(cand, "bin", "python"),
                os.path.join(cand, "bin", "python3"),
            ]
            pyexe = next((p for p in exe_candidates if os.path.isfile(p)), None)
            if pyexe:
                return os.path.normpath(os.path.abspath(pyexe)), ["-u"], None
            return (
                None,
                [],
                f"Python Env directory '{cand}' exists, but no python executable was found inside it "
                f"(checked bin/python, bin/python3, Scripts/python.exe, python.exe).",
            )

    # 3. Looks like a filesystem path that does not exist
    if os.sep in cleaned or (os.altsep and os.altsep in cleaned) or cleaned.startswith((".", "~")):
        return None, [], f"Python Env path does not exist: '{cleaned}'."

    # 4. Conda environment name
    conda_exe = shutil.which("conda")
    if not conda_exe:
        return (
            None,
            [],
            f"Python Env '{cleaned}' is not a local path and 'conda' was not found on PATH.",
        )
    return conda_exe, ["run", "--no-capture-output", "-n", cleaned, "python", "-u"], None


def parse_tqdm_progress(line: str) -> Optional[int]:
    """Extract integer percentage (0..100) from a tqdm status line, or None."""
    if not line:
        return None
    m = TQDM_PCT_RE.search(line)
    if m:
        pct = int(m.group(1))
        if 0 <= pct <= 100:
            return pct
    return None


# ---------------------------------------------------------------------------
# Fast disk-only Python environment discovery (zero subprocesses)
# ---------------------------------------------------------------------------

@dataclass
class DiscoveredEnv:
    name: str
    python_path: str
    env_dir: str
    has_esm_msr: bool
    has_esm: bool
    has_torch: bool
    label: str
    healthy: bool = True
    health_issues: Tuple[str, ...] = ()


def _find_python_in_env_dir(env_dir: str) -> Optional[str]:
    for rel in (
        os.path.join("bin", "python"),
        os.path.join("bin", "python3"),
        os.path.join("Scripts", "python.exe"),
        "python.exe",
    ):
        cand = os.path.join(env_dir, rel)
        if os.path.isfile(cand):
            return os.path.normpath(os.path.abspath(cand))
    return None


def _find_site_packages_dirs(env_dir: str) -> List[str]:
    sp_dirs: List[str] = []
    lib_dir = os.path.join(env_dir, "lib")
    if os.path.isdir(lib_dir):
        for sp in sorted(glob.glob(os.path.join(lib_dir, "python*", "site-packages"))):
            if os.path.isdir(sp):
                sp_dirs.append(sp)
    win_sp = os.path.join(env_dir, "Lib", "site-packages")
    if os.path.isdir(win_sp):
        sp_dirs.append(win_sp)
    return sp_dirs


def is_conda_env_dir(env_dir: str) -> bool:
    """Return True if ``env_dir`` is a Conda/Mamba environment (contains ``conda-meta/``)."""
    cleaned = (env_dir or "").strip()
    if not cleaned:
        return False
    expanded = os.path.normpath(os.path.abspath(os.path.expanduser(cleaned)))
    if os.path.isfile(expanded):
        parent = os.path.dirname(expanded)
        expanded = os.path.dirname(parent) if os.path.basename(parent).lower() in ("bin", "scripts") else parent
    return os.path.isdir(os.path.join(expanded, "conda-meta"))


def _parse_version_tuple(version_str: str) -> Optional[Tuple[int, ...]]:
    """Extract numeric leading release tuple (e.g. ``'1.14.1.post1' -> (1, 14, 1)``)."""
    m = re.match(r"^\s*(\d+(?:\.\d+)*)", str(version_str or ""))
    if not m:
        return None
    try:
        return tuple(int(p) for p in m.group(1).split("."))
    except ValueError:
        return None


def _read_macho_arches(path: str) -> Optional[Set[str]]:
    """Return Mach-O CPU architectures (``{'x86_64'}``, ``{'arm64'}``, or both) for a macOS binary, else ``None``."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(512)
    except OSError:
        return None
    if len(hdr) < 8:
        return None
    magic_be = struct.unpack(">I", hdr[:4])[0]
    arch_map = {0x01000007: "x86_64", 0x0100000C: "arm64"}
    if magic_be == 0xCAFEBABE:
        nfat = struct.unpack(">I", hdr[4:8])[0]
        # Guard against Java .class files (which share 0xCAFEBABE magic but have large minor/major versions)
        if not (1 <= nfat <= 16) or len(hdr) < 8 + 20 * nfat:
            return None
        arches: Set[str] = set()
        for i in range(nfat):
            cputype = struct.unpack(">I", hdr[8 + 20 * i : 12 + 20 * i])[0]
            if cputype in arch_map:
                arches.add(arch_map[cputype])
        return arches or None
    magic_le = struct.unpack("<I", hdr[:4])[0]
    if magic_le == 0xFEEDFACF:
        cputype = struct.unpack("<I", hdr[4:8])[0]
        return {arch_map[cputype]} if cputype in arch_map else None
    return None


def _read_dist_info_versions(sp_dir: str, pkg_names: Sequence[str]) -> Dict[str, List[str]]:
    """Collect installed distribution version strings for ``pkg_names`` from ``*.dist-info`` / ``*.egg-info``."""
    wanted = {p.lower().replace("-", "_") for p in pkg_names}
    found: Dict[str, List[str]] = defaultdict(list)
    try:
        entries = sorted(os.listdir(sp_dir))
    except OSError:
        return {}
    for entry in entries:
        low = entry.lower()
        if not (low.endswith(".dist-info") or low.endswith(".egg-info")):
            continue
        stem = entry[:-10] if low.endswith(".dist-info") else entry[:-9]
        parts = stem.split("-", 1)
        norm_name = parts[0].lower().replace("-", "_")
        if norm_name not in wanted:
            continue
        ver_str = parts[1] if len(parts) > 1 else ""
        # Prefer explicit Version: line from METADATA or PKG-INFO when present
        full = os.path.join(sp_dir, entry)
        meta_path = os.path.join(full, "METADATA") if low.endswith(".dist-info") else os.path.join(full, "PKG-INFO")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8", errors="ignore") as fh:
                    for _ in range(40):
                        line = fh.readline()
                        if not line or line in ("\n", "\r\n"):
                            break
                        if line.lower().startswith("version:"):
                            v = line.split(":", 1)[1].strip()
                            if v:
                                ver_str = v
                            break
            except OSError:
                pass
        if ver_str and ver_str not in found[norm_name]:
            found[norm_name].append(ver_str)
    return dict(found)


def _read_conda_meta_versions(env_dir: str, pkg_names: Sequence[str]) -> Dict[str, List[str]]:
    """Collect conda-tracked package versions from ``<env_dir>/conda-meta/*.json``."""
    meta_dir = os.path.join(env_dir, "conda-meta")
    if not os.path.isdir(meta_dir):
        return {}
    wanted = {p.lower().replace("-", "_") for p in pkg_names}
    found: Dict[str, List[str]] = defaultdict(list)
    try:
        entries = sorted(os.listdir(meta_dir))
    except OSError:
        return {}
    for entry in entries:
        if not entry.endswith(".json"):
            continue
        # Quick filename prefix pre-filter before parsing JSON
        prefix = entry.split("-", 1)[0].lower().replace("-", "_")
        if prefix not in wanted:
            continue
        try:
            with open(os.path.join(meta_dir, entry), "r", encoding="utf-8", errors="ignore") as fh:
                data = json.load(fh)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        name = str(data.get("name") or "").lower().replace("-", "_")
        ver = str(data.get("version") or "").strip()
        if name in wanted and ver and ver not in found[name]:
            found[name].append(ver)
    return dict(found)


def _detect_env_python_minor(env_dir: str, sp_dirs: Sequence[str]) -> Optional[Tuple[int, int]]:
    """Best-effort disk-only Python (major, minor) detection from ``pyvenv.cfg``, ``site-packages``, or ``conda-meta``."""
    pyvenv = os.path.join(env_dir, "pyvenv.cfg")
    if os.path.isfile(pyvenv):
        try:
            with open(pyvenv, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("version"):
                        m = re.search(r"(\d+)\.(\d+)", line)
                        if m:
                            return int(m.group(1)), int(m.group(2))
        except OSError:
            pass
    for sp in sp_dirs:
        m = re.search(r"python(\d+)\.(\d+)", sp.replace("\\", "/").lower())
        if m:
            return int(m.group(1)), int(m.group(2))
    conda_py = _read_conda_meta_versions(env_dir, ("python",)).get("python") or []
    for v in conda_py:
        vt = _parse_version_tuple(v)
        if vt and len(vt) >= 2:
            return vt[0], vt[1]
    return None


def inspect_python_env_health(
    python_path: str,
    *,
    system_name: Optional[str] = None,
    machine_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Zero-subprocess (<10 ms) disk health audit for a Python/conda/venv environment.

    Detects known environment contamination and pin violations that commonly occur when upgrading
    an older ``msr_venv`` or mixing ``conda install`` and ``pip install`` in place:
      - Unsupported Python version outside ``3.11–3.12``
      - Duplicate ``*.dist-info`` / ``*.egg-info`` metadata for core packages
      - Version disagreement between ``conda-meta/*.json`` and ``site-packages/*.dist-info``
      - Mixed SciPy 1.16+ ghost file (``scipy/spatial/transform/_rigid_transform.py``) with SciPy <1.15
      - Core ``pyproject.toml`` pin violations (``scipy`` outside ``[1.13, 1.15)``, ``pandas>=3``,
        ``peft>=1``, ``numpy>=2`` paired with ``torch<2.3``)
      - Broken PyPI ``openmm`` macOS ``universal2`` wheel (thin ``arm64`` ``libOpenMM.dylib`` under ``x86_64`` Python)
    """
    cleaned = (python_path or "").strip()
    base_result: Dict[str, Any] = {
        "env_dir": "",
        "python_path": "",
        "is_conda": False,
        "is_venv": False,
        "has_esm_msr": False,
        "has_esm": False,
        "has_torch": False,
        "python_version": None,
        "issues": [],
        "healthy": True,
        "summary": "",
    }
    if not cleaned:
        return base_result

    expanded = os.path.normpath(os.path.abspath(os.path.expanduser(cleaned)))
    env_dir = expanded
    py_exe = ""
    if os.path.isfile(expanded):
        py_exe = expanded
        parent = os.path.dirname(expanded)
        parent_low = os.path.basename(parent).lower()
        env_dir = os.path.dirname(parent) if parent_low in ("bin", "scripts") else parent
    elif os.path.isdir(expanded):
        py_exe = _find_python_in_env_dir(expanded) or ""
    else:
        return base_result

    if not os.path.isdir(env_dir):
        return base_result

    sp_dirs = _find_site_packages_dirs(env_dir)
    has_esm_msr, has_esm, has_torch = _inspect_env_packages(env_dir)
    is_conda = os.path.isdir(os.path.join(env_dir, "conda-meta"))
    is_venv = os.path.isfile(os.path.join(env_dir, "pyvenv.cfg"))
    py_ver = _detect_env_python_minor(env_dir, sp_dirs)

    issues: List[str] = []
    if py_ver is not None and not (py_ver[0] == 3 and 11 <= py_ver[1] < 13):
        issues.append(f"Unsupported Python {py_ver[0]}.{py_ver[1]} (requires Python 3.11–3.12)")

    tracked_pkgs = ("scipy", "numpy", "pandas", "peft", "torch", "esm", "openmm")
    conda_vers = _read_conda_meta_versions(env_dir, tracked_pkgs) if is_conda else {}

    # Aggregate dist-info versions across site-packages
    dist_vers: Dict[str, List[str]] = defaultdict(list)
    for sp in sp_dirs:
        per_sp = _read_dist_info_versions(sp, tracked_pkgs)
        for pkg, vers in per_sp.items():
            if len(vers) > 1:
                issues.append(
                    f"Duplicate '{pkg}' installs ({', '.join(vers)}) — mixed/contaminated site-packages"
                )
            for v in vers:
                if v not in dist_vers[pkg]:
                    dist_vers[pkg].append(v)

        # Specific smoking-gun fingerprint: SciPy 1.16+ _rigid_transform.py left inside SciPy <1.15
        rigid_tf = os.path.join(sp, "scipy", "spatial", "transform", "_rigid_transform.py")
        if os.path.isfile(rigid_tf):
            sp_scipy = per_sp.get("scipy") or []
            for sv in sp_scipy:
                svt = _parse_version_tuple(sv)
                if svt is not None and svt < (1, 15):
                    issues.append(
                        f"Corrupted SciPy (SciPy 1.16+ _rigid_transform.py mixed with scipy {sv})"
                    )
                    break

        # Broken PyPI openmm 8.6.1+ universal2 wheel on x86_64 macOS (thin arm64 libOpenMM.dylib)
        lib_openmm = os.path.join(sp, "OpenMM.libs", "lib", "libOpenMM.dylib")
        if os.path.isfile(lib_openmm) and glob.glob(os.path.join(sp, "openmm", "_openmm.cpython-*-darwin.so")):
            dylib_arches = _read_macho_arches(lib_openmm)
            py_arches = _read_macho_arches(py_exe) if py_exe and os.path.isfile(py_exe) else None
            sys_name = system_name or platform.system()
            mach = (machine_name or platform.machine() or "").strip().lower()
            is_x86_py = False
            if py_arches is not None:
                is_x86_py = (py_arches == {"x86_64"}) or ("x86_64" in py_arches and mach in ("x86_64", "amd64"))
            elif sys_name == "Darwin" and mach in ("x86_64", "amd64"):
                is_x86_py = True
            if is_x86_py and dylib_arches is not None and "x86_64" not in dylib_arches:
                issues.append(
                    "Broken macOS x86_64 OpenMM wheel (libOpenMM.dylib lacks x86_64 slice — causes dlopen crash)"
                )

    # Mixed conda + pip version disagreement for critical compiled libraries
    if is_conda and conda_vers:
        for pkg in ("scipy", "numpy", "pandas", "peft", "torch"):
            c_list = conda_vers.get(pkg) or []
            p_list = dist_vers.get(pkg) or []
            if c_list and p_list:
                c_norm = {_parse_version_tuple(v) for v in c_list}
                p_norm = {_parse_version_tuple(v) for v in p_list}
                if c_norm and p_norm and c_norm.isdisjoint(p_norm):
                    issues.append(
                        f"Mixed conda ({'/'.join(c_list)}) & pip ({'/'.join(p_list)}) '{pkg}' — contaminated env"
                    )

    # Hard pyproject.toml version pin checks
    for sv in dist_vers.get("scipy", ()):
        vt = _parse_version_tuple(sv)
        if vt is not None and (vt < (1, 13) or vt >= (1, 15)):
            issues.append(f"Incompatible scipy {sv} (requires scipy>=1.13,<1.15)")
            break
    for pv in dist_vers.get("pandas", ()):
        vt = _parse_version_tuple(pv)
        if vt is not None and vt >= (3, 0):
            issues.append(f"Incompatible pandas {pv} (requires pandas<3.0)")
            break
    for qv in dist_vers.get("peft", ()):
        vt = _parse_version_tuple(qv)
        if vt is not None and vt >= (1, 0):
            issues.append(f"Incompatible peft {qv} (requires peft<1.0)")
            break

    # NumPy 2.x + PyTorch < 2.3 ABI crash (e.g. Intel macOS PyTorch 2.2.2)
    np_tuples = [_parse_version_tuple(v) for v in dist_vers.get("numpy", ())]
    th_tuples = [_parse_version_tuple(v) for v in dist_vers.get("torch", ())]
    if any(nt is not None and nt >= (2, 0) for nt in np_tuples) and any(
        tt is not None and tt < (2, 3) for tt in th_tuples
    ):
        issues.append(
            f"Incompatible numpy ({dist_vers['numpy'][0]}) with PyTorch ({dist_vers['torch'][0]}) — requires numpy<2.0"
        )

    # Deduplicate preserving order
    uniq_issues = list(dict.fromkeys(issues))
    return {
        "env_dir": env_dir,
        "python_path": py_exe,
        "is_conda": is_conda,
        "is_venv": is_venv,
        "has_esm_msr": has_esm_msr,
        "has_esm": has_esm,
        "has_torch": has_torch,
        "python_version": py_ver,
        "issues": uniq_issues,
        "healthy": len(uniq_issues) == 0,
        "summary": "; ".join(uniq_issues[:2]),
    }


def classify_env_import_error(error_text: str) -> Optional[str]:
    """Return a concise environment-contamination reason if subprocess stderr shows a broken Python/binary install."""
    txt = str(error_text or "")
    if not txt.strip():
        return None
    if re.search(r"symbol not found in flat namespace|dlopen\([^)]*\)", txt, re.IGNORECASE):
        return "Broken native library / OpenMM wheel (macOS dlopen symbol mismatch)"
    if re.search(
        r"numpy\.dtype size changed|_ARRAY_API not found|compiled using NumPy 1\.x cannot be run in NumPy 2",
        txt,
        re.IGNORECASE,
    ):
        return "NumPy 1.x / 2.x binary ABI conflict in selected environment"
    if re.search(r"cannot import name\s+['\"][^'\"]+['\"]\s+from\s+['\"](?:scipy|numpy|pandas|torch|peft|esm)", txt):
        return "Mixed/corrupted scientific package install (conda/pip version mismatch)"
    if re.search(r"undefined symbol:|DLL load failed|libstdc\+\+\.so|libc\+\+\.\d+\.dylib", txt, re.IGNORECASE):
        return "Broken compiled C/C++ extension in selected environment"
    if re.search(r"\b(?:ModuleNotFoundError|ImportError)\s*:", txt):
        return "Python import/dependency error in selected environment"
    return None


def _inspect_env_packages(env_dir: str) -> Tuple[bool, bool, bool]:
    """Detect (has_esm_msr, has_esm, has_torch) via fast site-packages directory scan."""
    sp_dirs = _find_site_packages_dirs(env_dir)

    has_esm_msr = False
    has_esm = False
    has_torch = False

    for sp in sp_dirs:
        if os.path.isdir(os.path.join(sp, "torch")):
            has_torch = True
        if os.path.isdir(os.path.join(sp, "esm")):
            has_esm = True
        if os.path.isdir(os.path.join(sp, "esm_msr")):
            has_esm_msr = True
        if not has_esm_msr:
            try:
                entries = os.listdir(sp)
            except OSError:
                entries = []
            for fname in entries:
                low = fname.lower()
                if ("esm_msr" in low or "esm-msr" in low) and low.endswith(
                    (".pth", ".egg-link", ".dist-info", ".egg-info")
                ):
                    has_esm_msr = True
                    break
        if has_esm_msr and has_esm and has_torch:
            break

    return has_esm_msr, has_esm, has_torch


def inspect_python_env_packages(python_path: str) -> Tuple[bool, bool, bool]:
    """Detect ``(has_esm_msr, has_esm, has_torch)`` for a python executable or env folder."""
    cleaned = (python_path or "").strip()
    if not cleaned:
        return False, False, False
    expanded = os.path.normpath(os.path.abspath(os.path.expanduser(cleaned)))
    env_dir = expanded
    if os.path.isfile(expanded):
        parent = os.path.dirname(expanded)
        parent_low = os.path.basename(parent).lower()
        env_dir = os.path.dirname(parent) if parent_low in ("bin", "scripts") else parent
    if not os.path.isdir(env_dir):
        return False, False, False
    return _inspect_env_packages(env_dir)


def discover_python_environments(base_repo_path: Optional[str] = None) -> List[DiscoveredEnv]:
    """Scan local conda/mamba/venv directories on disk (zero subprocesses, <300 ms).

    Returns environments ranked with ESM-MSR + ESM + PyTorch installs first.
    """
    candidate_dirs: List[str] = []

    # 1. Active environment variables
    for env_var in ("CONDA_PREFIX", "VIRTUAL_ENV"):
        val = (os.environ.get(env_var) or "").strip()
        if val and os.path.isdir(val):
            candidate_dirs.append(val)

    # 2. ~/.conda/environments.txt
    home = os.path.expanduser("~")
    envs_txt = os.path.join(home, ".conda", "environments.txt")
    if os.path.isfile(envs_txt):
        try:
            with open(envs_txt, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    p = line.strip()
                    if p and os.path.isdir(p):
                        candidate_dirs.append(p)
        except OSError:
            pass

    # 3. Common conda / mamba / miniforge roots (Linux, macOS, Windows) and their envs/* children
    conda_roots = [
        os.path.join(home, "miniconda3"),
        os.path.join(home, "anaconda3"),
        os.path.join(home, "mambaforge"),
        os.path.join(home, "miniforge3"),
        os.path.join(home, "micromamba"),
        os.path.join(home, ".conda"),
        os.path.join(home, "opt", "miniconda3"),
        os.path.join(home, "opt", "anaconda3"),
        "/opt/conda",
        "/opt/anaconda3",
        "/opt/miniconda3",
        "/opt/homebrew/Caskroom/miniconda/base",
        "/opt/homebrew/Caskroom/miniforge/base",
    ]
    local_app_data = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local_app_data:
        for sub in ("miniconda3", "anaconda3", "miniforge3", "mambaforge", os.path.join("Continuum", "anaconda3")):
            conda_roots.append(os.path.join(local_app_data, sub))
        py_prog = os.path.join(local_app_data, "Programs", "Python")
        if os.path.isdir(py_prog):
            try:
                for entry in sorted(os.listdir(py_prog)):
                    full = os.path.join(py_prog, entry)
                    if os.path.isdir(full):
                        candidate_dirs.append(full)
            except OSError:
                pass
    prog_data = (os.environ.get("ProgramData") or os.environ.get("PROGRAMDATA") or "").strip()
    if prog_data:
        for sub in ("miniconda3", "anaconda3", "Miniforge3", "Mambaforge"):
            conda_roots.append(os.path.join(prog_data, sub))

    for root in conda_roots:
        if os.path.isdir(root):
            candidate_dirs.append(root)
            envs_sub = os.path.join(root, "envs")
            if os.path.isdir(envs_sub):
                try:
                    for entry in sorted(os.listdir(envs_sub)):
                        full = os.path.join(envs_sub, entry)
                        if os.path.isdir(full):
                            candidate_dirs.append(full)
                except OSError:
                    pass

    # 4. Repo-local virtualenvs (including README's default 'msr_venv') & user-level GUI venv
    if base_repo_path and str(base_repo_path).strip():
        repo_dir = os.path.expanduser(str(base_repo_path).strip())
        if os.path.isdir(repo_dir):
            for venv_name in ("msr_venv", ".venv", "venv", "env"):
                cand = os.path.join(repo_dir, venv_name)
                if os.path.isdir(cand):
                    candidate_dirs.append(cand)
    user_gui_venv = os.path.join(home, ".esm_msr", "msr_venv")
    if os.path.isdir(user_gui_venv):
        candidate_dirs.append(user_gui_venv)

    discovered: List[DiscoveredEnv] = []
    seen_real_envs: Set[str] = set()

    for raw_dir in candidate_dirs:
        env_dir = os.path.normpath(os.path.abspath(raw_dir))
        py_path = _find_python_in_env_dir(env_dir)
        if not py_path:
            continue
        real_env = os.path.realpath(env_dir)
        if real_env in seen_real_envs:
            continue
        seen_real_envs.add(real_env)

        name = os.path.basename(env_dir.rstrip(os.sep)) or env_dir
        health = inspect_python_env_health(py_path)
        has_esm_msr = bool(health["has_esm_msr"])
        has_esm = bool(health["has_esm"])
        has_torch = bool(health["has_torch"])
        is_healthy = bool(health["healthy"])
        health_issues = tuple(health["issues"])
        tags: List[str] = []
        if has_esm_msr:
            tags.append("esm_msr")
        if has_esm:
            tags.append("esm")
        if has_torch:
            tags.append("torch")
        if not is_healthy:
            tags.append("needs repair")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        label = f"{name}{tag_str} \u2014 {py_path}"

        discovered.append(
            DiscoveredEnv(
                name=name,
                python_path=py_path,
                env_dir=env_dir,
                has_esm_msr=has_esm_msr,
                has_esm=has_esm,
                has_torch=has_torch,
                label=label,
                healthy=is_healthy,
                health_issues=health_issues,
            )
        )

    discovered.sort(
        key=lambda e: (
            not (e.healthy and e.has_esm_msr and e.has_esm and e.has_torch),
            not (e.healthy and e.has_torch and e.has_esm),
            not e.has_esm_msr,
            not (e.has_torch and e.has_esm),
            not e.has_torch,
            not e.has_esm,
            not e.healthy,
            e.name.lower(),
            e.python_path,
        )
    )
    return discovered


# ---------------------------------------------------------------------------
# Parsed CSV container & RankedPair selection
# ---------------------------------------------------------------------------

def _finite_float_or_none(arr: Optional[np.ndarray], idx: int) -> Optional[float]:
    if arr is None:
        return None
    val = float(arr[idx])
    return val if np.isfinite(val) else None


def _finite_int_or_none(arr: Optional[np.ndarray], idx: int) -> Optional[int]:
    if arr is None:
        return None
    val = float(arr[idx])
    return int(round(val)) if np.isfinite(val) else None


@dataclass
class ParsedCSVData:
    filepath: str
    ok: bool = False
    error: str = ""
    warnings: List[str] = field(default_factory=list)
    available_score_cols: Set[str] = field(default_factory=set)
    available_epi_cols: List[str] = field(default_factory=list)
    effective_score_col: str = ""
    singles_score_col: str = ""
    singles_score_fallback_note: Optional[str] = None
    is_two_stage_csv: bool = False
    auto_fallback_score_col: Optional[str] = None
    auto_fallback_mode: Optional[str] = None
    effective_epi_col: Optional[str] = None
    chains_in_csv: List[str] = field(default_factory=list)
    selected_chain: str = ""
    chain_matched: bool = True
    n_singles_total: int = 0
    n_doubles_total: int = 0
    n_multis_total: int = 0
    n_singles: int = 0
    n_doubles: int = 0
    n_multis: int = 0
    n_higher_order: int = 0
    multi_orders: List[int] = field(default_factory=list)
    n_positions: int = 0
    score_min: Optional[float] = None
    score_max: Optional[float] = None
    residue_scores_data: Dict[ResKey, Tuple[float, str]] = field(default_factory=dict)
    all_singles_scores: Dict[Tuple[str, PosKey, str], float] = field(default_factory=dict)
    wt_residues: Dict[ResKey, str] = field(default_factory=dict)
    single_records: List[Dict[str, Any]] = field(default_factory=list)
    double_records: List[Dict[str, Any]] = field(default_factory=list)
    multi_records: List[Dict[str, Any]] = field(default_factory=list)
    epistasis_rows: List[Dict[str, Any]] = field(default_factory=list)
    backbone_mutation: str = ""
    backbone_ref: str = ""
    backbone_tokens: Tuple[Dict[str, Any], ...] = ()
    backbone_positions: Tuple[PosKey, ...] = ()
    singles_projected_from_compound: bool = False


# Convenience alias
ParsedCSV = ParsedCSVData


@dataclass
class RankedPair:
    rank: int
    color_hex: str
    chain: str
    mut_str: str
    mut1_str: str
    mut2_str: str
    pos1: PosKey
    pos2: PosKey
    wt1: str
    mut1: str
    wt2: str
    mut2: str
    score: float
    combined_pred: Optional[float] = None
    epi_score: Optional[float] = None
    wt_pred: Optional[float] = None
    mt_pred: Optional[float] = None
    stage1_additive_pred: Optional[float] = None
    additive_rank: Optional[int] = None
    full_rank: Optional[int] = None
    rank_change: Optional[int] = None
    dist: Optional[float] = None
    shared_positions: Tuple[PosKey, ...] = ()
    mutations: Tuple[Dict[str, Any], ...] = ()
    n_mut: int = 2

    def site_entries(self) -> List[Dict[str, Any]]:
        """Return per-site dicts ({mut_str, pos, wt, mut}) for all k sites (k >= 2)."""
        if self.mutations:
            return list(self.mutations)
        return [
            {"mut_str": self.mut1_str, "pos": self.pos1, "wt": self.wt1, "mut": self.mut1},
            {"mut_str": self.mut2_str, "pos": self.pos2, "wt": self.wt2, "mut": self.mut2},
        ]

    def display_label(self) -> str:
        """Return 'A1V + G2A + ...' display text across all mutated sites."""
        return " + ".join(s["mut_str"] for s in self.site_entries())


def parse_esm_msr_csv(
    filepath: str,
    requested_score_col: str = "combined_pred",
    requested_epi_col: str = "epi_pred",
    mode: str = "Singles",
    target_chain: str = "",
    exclude_wt_aa: Optional[Set[str]] = None,
    exclude_mt_aa: Optional[Set[str]] = None,
    allow_mode_fallback: bool = True,
) -> ParsedCSVData:
    """Parse an ESM-MSR prediction CSV with zero third-party DataFrame dependencies.

    Handles:
      - Case-duplicate columns
      - Negative residue indices and PDB insertion codes
      - Missing combined_pred/mt_lora_pred (--skip_reverse auto-fallback to wt_lora_pred)
      - Unified two-stage fast-doubles CSVs (Stage-1 singles with wt_lora_pred + Stage-2 doubles with combined_pred)
      - Both epi_pred and combined_dddg_pred epistasis columns
      - Non-finite (NaN/Inf) filtering while preserving valid 0.0 scores
      - Target chain filtering with informative reporting
      - Structured single_records, double_records, and epistasis_rows for tables and visualization
    """
    result = ParsedCSVData(filepath=filepath, selected_chain=(target_chain or "").strip())

    if not filepath or not os.path.isfile(filepath):
        result.error = f"CSV file not found: '{filepath}'."
        return result

    try:
        cols, n_rows, dup_cols = _read_csv_columns(filepath)
    except Exception as e:
        result.error = f"Failed to read CSV '{os.path.basename(filepath)}': {e}"
        return result

    if n_rows == 0:
        result.error = f"CSV '{os.path.basename(filepath)}' is empty."
        return result

    if dup_cols:
        result.warnings.append(
            f"Resolved case-duplicate CSV column(s): {', '.join(dup_cols)}."
        )

    if "mut_type_pdb" not in cols:
        result.error = (
            "Missing required column 'mut_type_pdb'. Ensure your CSV was generated with ESM-MSR inference.py."
        )
        return result

    if "chain" not in cols:
        result.error = "Missing required column 'chain' in CSV."
        return result

    # Inspect which score and epistasis columns exist with at least one finite numeric value.
    numeric_arrays: Dict[str, np.ndarray] = {}
    for col in SCORE_COLUMNS:
        if col in cols:
            arr = _to_float_array(cols[col])
            if bool(np.isfinite(arr).any()):
                result.available_score_cols.add(col)
                numeric_arrays[col] = arr

    for col in EPISTASIS_COLUMNS:
        if col in cols:
            arr = _to_float_array(cols[col])
            if bool(np.isfinite(arr).any()):
                result.available_epi_cols.append(col)
                numeric_arrays[col] = arr

    # Optional enrichment columns (two-stage metadata + heavy-atom distance).
    optional_numeric_cols = (
        "stage1_additive_pred",
        "additive_rank",
        "full_rank",
        "rank_change",
        "dist",
    )
    for col in optional_numeric_cols:
        if col in cols:
            arr = _to_float_array(cols[col])
            if bool(np.isfinite(arr).any()):
                numeric_arrays[col] = arr

    if any(c in numeric_arrays for c in ("stage1_additive_pred", "additive_rank", "full_rank", "rank_change")):
        result.is_two_stage_csv = True

    if not result.available_score_cols:
        result.error = (
            "No usable numeric score columns found in CSV "
            f"(expected at least one of {', '.join(SCORE_COLUMNS)})."
        )
        return result

    # Parse mutation strings & chain IDs cleanly using stdlib strings.
    parsed_list = [parse_mut_string(v) for v in cols["mut_type_pdb"]]
    mut_lens = np.array([len(m) for m in parsed_list], dtype=np.int64)
    chain_list = [str(c).strip() for c in cols["chain"]]

    n_invalid_muts = int((mut_lens == 0).sum())
    if n_invalid_muts > 0:
        result.warnings.append(
            f"Skipped {n_invalid_muts} row(s) with unparseable 'mut_type_pdb' values."
        )

    valid_mut_mask = mut_lens > 0
    if not valid_mut_mask.any():
        result.error = "No parseable mutations found in 'mut_type_pdb'."
        return result

    # Record available chains across all valid rows.
    chains_seen = sorted({chain_list[i] for i in range(len(chain_list)) if valid_mut_mask[i] and chain_list[i]})
    result.chains_in_csv = chains_seen
    result.n_singles_total = int((mut_lens == 1).sum())
    result.n_doubles_total = int((mut_lens == 2).sum())
    result.n_multis_total = int((mut_lens >= 2).sum())

    # Resolve effective score column (auto-fallback for --skip_reverse CSVs).
    if requested_score_col in result.available_score_cols:
        eff_score_col = requested_score_col
    elif "wt_lora_pred" in result.available_score_cols:
        eff_score_col = "wt_lora_pred"
        result.auto_fallback_score_col = eff_score_col
        result.warnings.append(
            f"'{requested_score_col}' not present in CSV; automatically using 'wt_lora_pred'."
        )
    else:
        eff_score_col = next(c for c in SCORE_COLUMNS if c in result.available_score_cols)
        result.auto_fallback_score_col = eff_score_col
        result.warnings.append(
            f"'{requested_score_col}' not present in CSV; automatically using '{eff_score_col}'."
        )
    result.effective_score_col = eff_score_col

    # Resolve effective epistasis column (prefer requested if present, else epi_pred, else combined_dddg_pred).
    if requested_epi_col in result.available_epi_cols:
        result.effective_epi_col = requested_epi_col
    elif "epi_pred" in result.available_epi_cols:
        result.effective_epi_col = "epi_pred"
    elif "combined_dddg_pred" in result.available_epi_cols:
        result.effective_epi_col = "combined_dddg_pred"
    else:
        result.effective_epi_col = None

    # Target chain filtering.
    sel_chain = result.selected_chain
    if sel_chain:
        if sel_chain not in chains_seen:
            result.chain_matched = False
            chains_str = ", ".join(chains_seen) if chains_seen else "(none)"
            result.error = (
                f"Selected chain '{sel_chain}' has no matching rows in CSV "
                f"(available chain(s): {chains_str})."
            )
            return result
        chain_mask = np.array([c == sel_chain for c in chain_list], dtype=bool)
    else:
        chain_mask = np.ones(len(chain_list), dtype=bool)

    # Read optional fixed backbone mutation metadata emitted by backbone-aware screens.
    bb_col = cols.get("backbone_mutation")
    bb_ref_col = cols.get("backbone_ref")
    if bb_col is not None:
        bb_vals = [
            str(bb_col[i]).strip()
            for i in range(len(bb_col))
            if valid_mut_mask[i] and chain_mask[i] and str(bb_col[i]).strip() and str(bb_col[i]).strip().lower() not in ("nan", "none", "-")
        ]
        if bb_vals:
            bb_toks, bb_errs = parse_backbone_mutations(bb_vals[0])
            if bb_toks and not bb_errs:
                result.backbone_mutation = format_backbone_mutations(bb_toks)
                result.backbone_tokens = tuple(bb_toks)
                result.backbone_positions = tuple(t["pos_key"] for t in bb_toks)
                if bb_ref_col is not None:
                    ref_vals = [
                        str(bb_ref_col[i]).strip().lower()
                        for i in range(len(bb_ref_col))
                        if valid_mut_mask[i] and chain_mask[i] and str(bb_ref_col[i]).strip() and str(bb_ref_col[i]).strip().lower() not in ("nan", "none")
                    ]
                    if ref_vals and ref_vals[0] in ("background", "wt"):
                        result.backbone_ref = ref_vals[0]
                if not result.backbone_ref:
                    result.backbone_ref = "background"

    bb_exact_set: Set[Tuple[PosKey, str, str]] = (
        {(t["pos_key"], t["wt"], t["mut"]) for t in result.backbone_tokens}
        if (result.backbone_ref == "wt" and result.backbone_tokens)
        else set()
    )

    # Amino-acid exclusion filters (in compound WT mode, apply AA filters to additional mutations only
    # so fixing e.g. A12C does not cause 'No Mut Cys' to discard the entire dataset).
    ex_wt = {a.upper() for a in (exclude_wt_aa or set())}
    ex_mt = {a.upper() for a in (exclude_mt_aa or set())}

    def _keep_aa(muts: List[dict]) -> bool:
        if not ex_wt and not ex_mt:
            return True
        if bb_exact_set:
            non_bb = [m for m in muts if (m["pos_key"], m["wt"], m["mut"]) not in bb_exact_set]
            check_muts = non_bb if non_bb else muts
        else:
            check_muts = muts
        for m in check_muts:
            if m["wt"] in ex_wt or m["mut"] in ex_mt:
                return False
        return True

    aa_mask = np.array([valid_mut_mask[i] and _keep_aa(parsed_list[i]) for i in range(len(parsed_list))], dtype=bool)
    row_mask = valid_mut_mask & chain_mask & aa_mask
    if not row_mask.any():
        result.error = "Global amino-acid filters removed all mutations for the selected chain."
        return result

    score_arr = numeric_arrays[eff_score_col]
    wt_arr = numeric_arrays.get("wt_lora_pred")
    mt_arr = numeric_arrays.get("mt_lora_pred")
    comb_arr_opt = numeric_arrays.get("combined_pred")

    # Determine which score array to use for singles:
    # In two-stage fast-doubles CSVs, Stage-1 singles have finite wt_lora_pred while combined_pred/mt_lora_pred are NaN.
    # In Original-WT compound CSVs (backbone_ref == 'wt'), rows of length |B| + 1 that include all fixed backbone
    # mutations B are projected onto their single additional mutation so Singles & 2D Heatmap views work seamlessly.
    singles_indices = np.flatnonzero(row_mask & (mut_lens == 1))
    projected_single_pairs: List[Tuple[int, dict]] = []
    if len(singles_indices) == 0 and bb_exact_set:
        target_len = len(bb_exact_set) + 1
        cand_idx = np.flatnonzero(row_mask & (mut_lens == target_len))
        for idx in cand_idx:
            toks = parsed_list[idx]
            matched_bb = 0
            extra_tok = None
            for m_tok in toks:
                if (m_tok["pos_key"], m_tok["wt"], m_tok["mut"]) in bb_exact_set:
                    matched_bb += 1
                else:
                    extra_tok = m_tok
            if matched_bb == len(bb_exact_set) and extra_tok is not None:
                projected_single_pairs.append((int(idx), extra_tok))
        if projected_single_pairs:
            singles_indices = np.array([p[0] for p in projected_single_pairs], dtype=np.int64)
            result.singles_projected_from_compound = True
            result.n_singles_total = max(result.n_singles_total, len(projected_single_pairs))

    singles_score_arr = score_arr
    result.singles_score_col = eff_score_col

    if len(singles_indices) > 0 and eff_score_col != "wt_lora_pred" and wt_arr is not None:
        primary_finite_singles = int(np.isfinite(score_arr[singles_indices]).sum())
        wt_finite_singles = int(np.isfinite(wt_arr[singles_indices]).sum())
        if primary_finite_singles == 0 and wt_finite_singles > 0:
            singles_score_arr = wt_arr
            result.singles_score_col = "wt_lora_pred"
            result.is_two_stage_csv = True
            note = (
                f"Single-mutant rows use Stage-1 'wt_lora_pred' because '{eff_score_col}' is only "
                f"populated on Stage-2 doubles."
            )
            result.singles_score_fallback_note = note
            result.warnings.append(note)
        elif 0 < primary_finite_singles < wt_finite_singles:
            singles_score_arr = wt_arr
            result.singles_score_col = "wt_lora_pred"
            note = (
                f"Single-mutant rows use 'wt_lora_pred' for consistent coverage across all "
                f"{wt_finite_singles} singles ({primary_finite_singles} also had '{eff_score_col}')."
            )
            result.singles_score_fallback_note = note
            result.warnings.append(note)

    # Aggregate singles (preserving valid 0.0 scores, filtering non-finite values, averaging duplicate entries).
    single_accum: Dict[Tuple[str, PosKey, str], List[float]] = defaultdict(list)
    single_meta: Dict[Tuple[str, PosKey, str], Dict[str, Any]] = {}
    wt_residues: Dict[ResKey, str] = {}
    nonfinite_singles = 0

    single_iter: List[Tuple[int, dict]] = (
        projected_single_pairs
        if projected_single_pairs
        else [(int(idx), parsed_list[int(idx)][0]) for idx in singles_indices]
    )

    for idx, m0 in single_iter:
        val = float(singles_score_arr[idx])
        if not np.isfinite(val):
            nonfinite_singles += 1
            continue
        c = chain_list[idx]
        key = (c, m0["pos_key"], m0["mut"])
        single_accum[key].append(val)
        wt_residues[(c, m0["pos_key"])] = m0["wt"]
        if key not in single_meta:
            single_meta[key] = {
                "chain": c,
                "pos_key": m0["pos_key"],
                "pos": m0["pos"],
                "icode": m0["icode"],
                "wt": m0["wt"],
                "mut": m0["mut"],
                "mut_str": f"{m0['wt']}{format_res_pos(m0['pos_key'])}{m0['mut']}",
                "wt_pred": _finite_float_or_none(wt_arr, idx),
                "mt_pred": _finite_float_or_none(mt_arr, idx),
                "combined_pred": _finite_float_or_none(comb_arr_opt, idx),
            }

    if nonfinite_singles > 0:
        result.warnings.append(f"Ignored {nonfinite_singles} single-mutant row(s) with NaN/Inf scores.")

    all_singles_scores: Dict[Tuple[str, PosKey, str], float] = {}
    by_pos: Dict[ResKey, Tuple[float, str]] = {}
    all_vals: List[float] = []
    single_records: List[Dict[str, Any]] = []

    if single_accum:
        for (c, pos_key, mut_aa), vals in single_accum.items():
            mean_val = float(np.mean(vals))
            all_singles_scores[(c, pos_key, mut_aa)] = mean_val
            all_vals.append(mean_val)
            res_key = (c, pos_key)
            prev = by_pos.get(res_key)
            if prev is None or mean_val > prev[0]:
                by_pos[res_key] = (mean_val, mut_aa)
            rec = dict(single_meta[(c, pos_key, mut_aa)])
            rec["score"] = mean_val
            single_records.append(rec)

        single_records.sort(key=lambda r: (-r["score"], r["chain"], r["pos"], r["icode"], r["mut"]))

    result.all_singles_scores = all_singles_scores
    result.residue_scores_data = by_pos
    result.wt_residues = wt_residues
    result.single_records = single_records
    result.n_singles = len(all_singles_scores)
    result.n_positions = len(by_pos)
    if all_vals:
        result.score_min = float(min(all_vals))
        result.score_max = float(max(all_vals))

    # Build structured multi_records (all k >= 2), double_records (k == 2), and epistasis_rows (all k >= 2).
    multi_indices = np.flatnonzero(row_mask & (mut_lens >= 2))
    epi_col = result.effective_epi_col

    if len(multi_indices) > 0:
        epi_arr = numeric_arrays.get(epi_col) if epi_col is not None else None
        comb_arr = comb_arr_opt if comb_arr_opt is not None else score_arr
        s1_arr = numeric_arrays.get("stage1_additive_pred")
        add_rank_arr = numeric_arrays.get("additive_rank")
        full_rank_arr = numeric_arrays.get("full_rank")
        rank_chg_arr = numeric_arrays.get("rank_change")
        dist_arr = numeric_arrays.get("dist")

        epi_rows: List[Dict[str, Any]] = []
        double_records: List[Dict[str, Any]] = []
        multi_records: List[Dict[str, Any]] = []
        nonfinite_multis = 0
        orders_seen: Set[int] = set()
        projected_single_idx_set: Set[int] = {p[0] for p in projected_single_pairs}

        for idx in multi_indices:
            comb_val = float(comb_arr[idx])
            primary_val = float(score_arr[idx])
            eff_multi_score = primary_val if np.isfinite(primary_val) else comb_val
            epi_val = float(epi_arr[idx]) if epi_arr is not None else float("nan")

            if epi_arr is not None:
                if not np.isfinite(epi_val) or not np.isfinite(comb_val):
                    # In Original-WT compound two-stage / MCMC CSVs, Stage-1 / extra WT-pass projected
                    # singles intentionally carry finite wt_lora_pred and NaN combined_pred/epi_pred;
                    # do not report them as malformed NaN multi-mutants.
                    if (
                        int(idx) in projected_single_idx_set
                        and wt_arr is not None
                        and np.isfinite(float(wt_arr[idx]))
                    ):
                        continue
                    nonfinite_multis += 1
                    continue
            else:
                if not np.isfinite(eff_multi_score):
                    nonfinite_multis += 1
                    continue

            mut_tokens = parsed_list[idx]
            n_m = len(mut_tokens)
            m0, m1 = mut_tokens[0], mut_tokens[1]
            c = chain_list[idx]
            site_entries = tuple(
                {
                    "mut_str": f"{mt_d['wt']}{format_res_pos(mt_d['pos_key'])}{mt_d['mut']}",
                    "pos": mt_d["pos_key"],
                    "pos_pdb": mt_d["pos"],
                    "wt": mt_d["wt"],
                    "mut": mt_d["mut"],
                }
                for mt_d in mut_tokens
            )
            mut1_str = site_entries[0]["mut_str"]
            mut2_str = site_entries[1]["mut_str"]
            mut_str = ":".join(se["mut_str"] for se in site_entries)
            positions_tup = tuple(se["pos"] for se in site_entries)

            wt_v = _finite_float_or_none(wt_arr, idx)
            mt_v = _finite_float_or_none(mt_arr, idx)
            comb_v = comb_val if np.isfinite(comb_val) else None
            epi_v = epi_val if np.isfinite(epi_val) else None
            s1_v = _finite_float_or_none(s1_arr, idx)
            add_r = _finite_int_or_none(add_rank_arr, idx)
            full_r = _finite_int_or_none(full_rank_arr, idx)
            r_chg = _finite_int_or_none(rank_chg_arr, idx)
            dist_v = _finite_float_or_none(dist_arr, idx)

            if r_chg is None and add_r is not None and full_r is not None:
                r_chg = add_r - full_r

            mrec = {
                "chain": c,
                "mut_str": mut_str,
                "mut1_str": mut1_str,
                "mut2_str": mut2_str,
                "pos1": m0["pos_key"],
                "pos2": m1["pos_key"],
                "pos1_pdb": m0["pos"],
                "pos2_pdb": m1["pos"],
                "wt1": m0["wt"],
                "mut1": m0["mut"],
                "wt2": m1["wt"],
                "mut2": m1["mut"],
                "mutations": site_entries,
                "positions": positions_tup,
                "n_mut": n_m,
                "score": float(eff_multi_score),
                "combined_pred": comb_v,
                "epi_score": epi_v,
                "wt_pred": wt_v,
                "mt_pred": mt_v,
                "stage1_additive_pred": s1_v,
                "additive_rank": add_r,
                "full_rank": full_r,
                "rank_change": r_chg,
                "dist": dist_v,
            }
            multi_records.append(mrec)
            orders_seen.add(n_m)

            if n_m == 2:
                double_records.append(mrec)
            if epi_arr is not None:
                erow: Dict[str, Any] = {
                    "chain_id": c,
                    "pos1_key": m0["pos_key"],
                    "pos1_pdb": m0["pos"],
                    "wt1": m0["wt"],
                    "mut1": m0["mut"],
                    "pos2_key": m1["pos_key"],
                    "pos2_pdb": m1["pos"],
                    "wt2": m1["wt"],
                    "mut2": m1["mut"],
                    "n_mut": n_m,
                    "mutations": site_entries,
                    "positions": positions_tup,
                    "dddg_pred": epi_val,
                    "combined_pred": comb_val,
                    "mut_str": mut_str,
                }
                if wt_v is not None:
                    erow["wt_lora_pred"] = wt_v
                if mt_v is not None:
                    erow["mt_lora_pred"] = mt_v
                if s1_v is not None:
                    erow["stage1_additive_pred"] = s1_v
                if add_r is not None:
                    erow["additive_rank"] = add_r
                if full_r is not None:
                    erow["full_rank"] = full_r
                if r_chg is not None:
                    erow["rank_change"] = r_chg
                if dist_v is not None:
                    erow["dist"] = dist_v
                epi_rows.append(erow)

        if nonfinite_multis > 0:
            result.warnings.append(f"Ignored {nonfinite_multis} multi-mutant row(s) with NaN/Inf scores.")

        def _multi_sort_key(r: Dict[str, Any]):
            return (
                r["full_rank"] if r["full_rank"] is not None else 10**12,
                -r["score"],
                r["mut_str"],
            )

        if multi_records:
            multi_records.sort(key=_multi_sort_key)
            result.multi_records = multi_records
            result.n_multis = len(multi_records)
            result.multi_orders = sorted(orders_seen)

        if double_records:
            double_records.sort(key=_multi_sort_key)
            result.double_records = double_records
            result.n_doubles = len(double_records)

        if epi_rows:
            result.epistasis_rows = epi_rows

    n_higher_order = sum(1 for r in result.multi_records if r.get("n_mut", 2) >= 3)
    result.n_higher_order = n_higher_order
    if n_higher_order > 0:
        result.warnings.append(
            f"Note: {n_higher_order} higher-order (3+ site) mutant row(s) loaded "
            "(supported in Top-M Ranked Pairs and WT/MT epistasis views)."
        )

    if not result.all_singles_scores and not result.multi_records:
        result.error = "No valid single or multi-mutant rows found in the CSV for the selected chain."
        return result

    if not result.all_singles_scores and result.multi_records:
        m_scores = [r["score"] for r in result.multi_records if np.isfinite(r["score"])]
        if m_scores:
            result.score_min = float(min(m_scores))
            result.score_max = float(max(m_scores))
        result.warnings.append(
            "CSV contains multi-mutants only (no single mutants); Singles, WT epistasis, and 2D heatmap are unavailable."
        )
        mode_low = (mode or "").strip().lower()
        if mode_low in ("singles", "wt epistasis") or not mode_low:
            if allow_mode_fallback:
                result.auto_fallback_mode = "Top-M Ranked Pairs"
            else:
                result.error = f"{mode} mode requires single mutations, which are not present in this CSV."
                return result

    # Validate epistasis mode requirements if user explicitly requested epistasis visualization.
    if "epistasis" in (mode or "").lower():
        if epi_col is None or not result.epistasis_rows:
            reason = (
                "an epistasis column ('epi_pred' or 'combined_dddg_pred') is not present in this CSV"
                if epi_col is None
                else "no valid multi-mutant rows were found in this CSV for the selected chain/filters"
            )
            if allow_mode_fallback:
                result.auto_fallback_mode = "Singles" if result.all_singles_scores else "Top-M Ranked Pairs"
                result.warnings.append(
                    f"{mode} mode unavailable ({reason}); automatically switching to {result.auto_fallback_mode} mode."
                )
            else:
                result.error = f"{mode} mode requested, but {reason}."
                return result

    result.ok = True
    return result


def _extract_pair_sort_value(rec: Dict[str, Any], sort_by: str) -> Optional[float]:
    key_norm = (sort_by or "combined_pred").strip().lower()
    mapping = {
        "combined_pred": "combined_pred",
        "stability": "combined_pred",
        "score": "score",
        "epi_pred": "epi_score",
        "epi_score": "epi_score",
        "epistasis": "epi_score",
        "dddg_pred": "epi_score",
        "combined_dddg_pred": "epi_score",
        "wt_lora_pred": "wt_pred",
        "wt_pred": "wt_pred",
        "mt_lora_pred": "mt_pred",
        "mt_pred": "mt_pred",
        "stage1_additive_pred": "stage1_additive_pred",
        "rank_change": "rank_change",
        "dist": "dist",
    }
    field_name = mapping.get(key_norm, key_norm)
    val = rec.get(field_name)
    if val is None and field_name == "combined_pred":
        val = rec.get("score")
    if val is None:
        return None
    fval = float(val)
    return fval if np.isfinite(fval) else None


def select_top_m_pairs(
    parsed: ParsedCSVData,
    top_m: int = 5,
    sort_by: str = "combined_pred",
    priority: str = "High score",
    diverse_positions: bool = True,
    max_pairs_per_pos: int = 1,
    min_dist: Optional[float] = None,
) -> List[RankedPair]:
    """Select up to top_m multi-mutants (doubles or higher-order 3..10-mutants) with distinct categorical colors.

    When diverse_positions=True, greedily selects highest-ranked multi-mutants while capping each
    residue position to at most max_pairs_per_pos appearances (default 1 = disjoint residues)
    so a single hub mutation cannot monopolize all Top-M slots.
    """
    source_records = (parsed.multi_records or parsed.double_records) if parsed is not None else None
    if not source_records or top_m <= 0:
        return []

    max_per_pos = max(1, int(max_pairs_per_pos))
    prio_low = (priority or "High score").strip().lower()

    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for rec in source_records:
        if min_dist is not None and min_dist > 0:
            d = rec.get("dist")
            if d is None or not np.isfinite(d) or d < min_dist:
                continue
        sval = _extract_pair_sort_value(rec, sort_by)
        if sval is None:
            continue
        candidates.append((sval, rec))

    if not candidates:
        return []

    if "low" in prio_low:
        candidates.sort(key=lambda item: (item[0], item[1]["mut_str"]))
    elif "abs" in prio_low or "mag" in prio_low:
        candidates.sort(key=lambda item: (-abs(item[0]), -item[0], item[1]["mut_str"]))
    else:
        candidates.sort(key=lambda item: (-item[0], item[1]["mut_str"]))

    chosen_recs: List[Dict[str, Any]] = []
    pos_counts: Counter = Counter()
    # In Original-WT compound mode, every row shares the fixed backbone position(s);
    # enforce diverse_positions over the additional variable sites so Top-M is not collapsed to 1.
    fixed_pos_set: Set[PosKey] = (
        set(parsed.backbone_positions)
        if (parsed is not None and parsed.backbone_ref == "wt" and parsed.backbone_positions)
        else set()
    )

    def _rec_positions(rec: Dict[str, Any]) -> Tuple[PosKey, ...]:
        if rec.get("positions"):
            return tuple(rec["positions"])
        return (rec["pos1"], rec["pos2"])

    for _, rec in candidates:
        if len(chosen_recs) >= top_m:
            break
        rec_pos = _rec_positions(rec)
        ch = rec["chain"]
        var_pos = tuple(pk for pk in rec_pos if pk not in fixed_pos_set) if fixed_pos_set else rec_pos
        check_pos = var_pos if var_pos else rec_pos
        if diverse_positions:
            if any(pos_counts[(ch, pk)] >= max_per_pos for pk in check_pos):
                continue
        chosen_recs.append(rec)
        for pk in check_pos:
            pos_counts[(ch, pk)] += 1

    # Identify any positions shared across >1 selected multi-mutant.
    shared_keys = {k for k, cnt in pos_counts.items() if cnt > 1}

    ranked: List[RankedPair] = []
    for idx, rec in enumerate(chosen_recs):
        ch = rec["chain"]
        rec_pos = _rec_positions(rec)
        shared: List[PosKey] = []
        seen_sh: Set[PosKey] = set()
        for pk in rec_pos:
            if (ch, pk) in shared_keys and pk not in seen_sh:
                shared.append(pk)
                seen_sh.add(pk)
        mut_entries = tuple(rec["mutations"]) if rec.get("mutations") else (
            {"mut_str": rec["mut1_str"], "pos": rec["pos1"], "wt": rec["wt1"], "mut": rec["mut1"]},
            {"mut_str": rec["mut2_str"], "pos": rec["pos2"], "wt": rec["wt2"], "mut": rec["mut2"]},
        )
        ranked.append(
            RankedPair(
                rank=idx + 1,
                color_hex=get_pair_color(idx),
                chain=ch,
                mut_str=rec["mut_str"],
                mut1_str=rec["mut1_str"],
                mut2_str=rec["mut2_str"],
                pos1=rec["pos1"],
                pos2=rec["pos2"],
                wt1=rec["wt1"],
                mut1=rec["mut1"],
                wt2=rec["wt2"],
                mut2=rec["mut2"],
                score=float(rec["score"]),
                combined_pred=rec.get("combined_pred"),
                epi_score=rec.get("epi_score"),
                wt_pred=rec.get("wt_pred"),
                mt_pred=rec.get("mt_pred"),
                stage1_additive_pred=rec.get("stage1_additive_pred"),
                additive_rank=rec.get("additive_rank"),
                full_rank=rec.get("full_rank"),
                rank_change=rec.get("rank_change"),
                dist=rec.get("dist"),
                shared_positions=tuple(shared),
                mutations=mut_entries,
                n_mut=int(rec.get("n_mut") or len(mut_entries)),
            )
        )

    return ranked


_YAML_FLOAT_RE_CACHE: Dict[str, re.Pattern] = {}


def read_hparams_lora_alphas(
    config_path: str = "",
    checkpoint_path: str = "",
    default_wt: float = 4.0,
    default_mt: float = 16.0,
) -> Tuple[float, float]:
    """Read (lora_alpha_wt, lora_alpha_mt) from a JSON/YAML config or sibling hparams.yaml without requiring PyYAML."""
    target = ""
    if config_path and os.path.isfile(config_path):
        target = config_path
    elif checkpoint_path and os.path.isfile(checkpoint_path):
        sib = os.path.join(os.path.dirname(checkpoint_path), "hparams.yaml")
        if os.path.isfile(sib):
            target = sib
    if not target:
        return float(default_wt), float(default_mt)

    try:
        with open(target, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return float(default_wt), float(default_mt)

    if target.lower().endswith(".json"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                wt_d = data.get("wt_config") if isinstance(data.get("wt_config"), dict) else {}
                mt_d = data.get("mt_config") if isinstance(data.get("mt_config"), dict) else {}
                wt_v = wt_d.get("lora_alpha", data.get("lora_alpha_wt", default_wt))
                mt_v = mt_d.get("lora_alpha", data.get("lora_alpha_mt", default_mt))
                return float(wt_v), float(mt_v)
        except Exception:
            return float(default_wt), float(default_mt)

    def _extract_yaml_float(key: str, fallback: float) -> float:
        pat = _YAML_FLOAT_RE_CACHE.get(key)
        if pat is None:
            pat = re.compile(rf"^\s*{re.escape(key)}\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", re.MULTILINE)
            _YAML_FLOAT_RE_CACHE[key] = pat
        m = pat.search(text)
        if not m:
            return float(fallback)
        try:
            return float(m.group(1))
        except ValueError:
            return float(fallback)

    return (
        _extract_yaml_float("lora_alpha_wt", default_wt),
        _extract_yaml_float("lora_alpha_mt", default_mt),
    )


# ---------------------------------------------------------------------------
# Base model specs, cache detection, and HuggingFace LoRA catalog (stdlib-only)
# ---------------------------------------------------------------------------

DEFAULT_HF_LORA_REPO = "sareeves96/esm-msr"
DOWNLOAD_DONE_PREFIX = "[DOWNLOAD_DONE] "

BASE_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "esm3_sm_open_v0": {
        "label": "ESM3-small-open (1.4B, structure + seq)",
        "short_name": "ESM3-small-open",
        "repo_id": "EvolutionaryScale/esm3-sm-open-v1",
        "alt_repo_ids": ("biohub/esm3-sm-open-v1",),
        "required_relpaths": (
            "data/weights/esm3_sm_open_v1.pth",
            "data/weights/esm3_structure_encoder_v0.pth",
        ),
        "approx_size": "~2.8 GB",
        "sequence_only": False,
        "bf16_recommended": False,
    },
    "esmc_600m": {
        "label": "ESMC-600M (600M, seq-only)",
        "short_name": "ESMC-600M",
        "repo_id": "EvolutionaryScale/esmc-600m-2024-12",
        "alt_repo_ids": (),
        "required_relpaths": ("data/weights/esmc_600m_2024_12_v0.pth",),
        "approx_size": "~1.2 GB",
        "sequence_only": True,
        "bf16_recommended": False,
    },
    "esmc_6b": {
        "label": "ESMC-6B (6B, seq-only)",
        "short_name": "ESMC-6B",
        "repo_id": "biohub/esmc-6b-2024-12",
        "alt_repo_ids": (),
        "required_relpaths": ("model.safetensors.index.json",),
        "approx_size": "~24 GB disk / ~12 GB bf16",
        "sequence_only": True,
        "bf16_recommended": True,
    },
    "esmc_300m": {
        "label": "ESMC-300M (300M, seq-only)",
        "short_name": "ESMC-300M",
        "repo_id": "EvolutionaryScale/esmc-300m-2024-12",
        "alt_repo_ids": (),
        "required_relpaths": ("data/weights/esmc_300m_2024_12_v0.pth",),
        "approx_size": "~0.6 GB",
        "sequence_only": True,
        "bf16_recommended": False,
    },
}

_BACKBONE_ALIASES: Dict[str, str] = {
    "esm3": "esm3_sm_open_v0",
    "esm3_sm_open_v0": "esm3_sm_open_v0",
    "esm3_sm_open_v1": "esm3_sm_open_v0",
    "esmc-600m": "esmc_600m",
    "esmc_600m": "esmc_600m",
    "esmc_600m_202412": "esmc_600m",
    "esmc-300m": "esmc_300m",
    "esmc_300m": "esmc_300m",
    "esmc_300m_202412": "esmc_300m",
    "esmc-6b": "esmc_6b",
    "esmc_6b": "esmc_6b",
    "esmc_6b_202412": "esmc_6b",
    "esmc-6b-2024-12": "esmc_6b",
    "biohub/esmc-6b-2024-12": "esmc_6b",
    "biohub/esmc-6b": "esmc_6b",
}

_YAML_BACKBONE_RE = re.compile(r"^\s*backbone\s*:\s*['\"]?([A-Za-z0-9_./-]+)['\"]?", re.MULTILINE)
_CKPT_EXTS = (".safetensors", ".ckpt")
_NAT_SORT_RE = re.compile(r"(\d+)")


def normalize_backbone_name(raw: Optional[str], default: str = "esm3_sm_open_v0") -> str:
    """Canonicalize a backbone string or alias to a key in BASE_MODEL_SPECS."""
    if not raw or not str(raw).strip():
        return default
    key = str(raw).strip().lower()
    return _BACKBONE_ALIASES.get(key, key if key in BASE_MODEL_SPECS else default)


def is_esmc_backbone_name(backbone: Optional[str]) -> bool:
    """Return True if ``backbone`` is an ESMC sequence-only model."""
    return normalize_backbone_name(backbone).startswith("esmc")


def infer_backbone_from_hf_uri(uri: Optional[str]) -> Optional[str]:
    """Infer canonical backbone hint from an ``hf://...`` URI subfolder/name, or return None."""
    if not uri or not str(uri).strip().lower().startswith("hf://"):
        return None
    low = str(uri).strip().lower()
    if "esmc-6b" in low or "esmc_6b" in low:
        return "esmc_6b"
    if "esmc-600m" in low or "esmc_600m" in low:
        return "esmc_600m"
    if "esmc-300m" in low or "esmc_300m" in low:
        return "esmc_300m"
    return None


def read_hparams_backbone(
    config_path: str = "",
    checkpoint_path: str = "",
    default: str = "esm3_sm_open_v0",
) -> str:
    """Read the canonical backbone name from a JSON/YAML config or sibling hparams.yaml (no PyYAML required)."""
    target = ""
    if config_path and os.path.isfile(config_path):
        target = config_path
    elif checkpoint_path and os.path.isfile(checkpoint_path):
        sib = os.path.join(os.path.dirname(checkpoint_path), "hparams.yaml")
        if os.path.isfile(sib):
            target = sib
    if not target:
        return default

    try:
        with open(target, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return default

    if target.lower().endswith(".json"):
        try:
            data = json.loads(text)
            if isinstance(data, dict) and data.get("backbone"):
                return normalize_backbone_name(str(data["backbone"]), default=default)
        except Exception:
            return default
        return default

    m = _YAML_BACKBONE_RE.search(text)
    if not m:
        return default
    raw = m.group(1).strip()
    if raw.lower() in ("null", "none", "~"):
        return default
    return normalize_backbone_name(raw, default=default)


def _is_complete_esmc_6b_dir(directory: str) -> bool:
    if not directory or not os.path.isdir(directory):
        return False
    if os.path.isfile(os.path.join(directory, "esmc_6b_bf16_remapped.safetensors")):
        return True
    idx_p = os.path.join(directory, "model.safetensors.index.json")
    if not os.path.isfile(idx_p):
        return False
    try:
        with open(idx_p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        shards = set((data.get("weight_map") or {}).values())
    except Exception:
        return False
    return bool(shards) and all(os.path.isfile(os.path.join(directory, s)) for s in shards)


def _is_complete_base_dir(backbone: str, directory: str) -> bool:
    bb = normalize_backbone_name(backbone)
    if not directory or not os.path.isdir(directory):
        return False
    if bb == "esmc_6b":
        return _is_complete_esmc_6b_dir(directory)
    spec = BASE_MODEL_SPECS.get(bb)
    if not spec:
        return False
    return all(os.path.isfile(os.path.join(directory, rel)) for rel in spec["required_relpaths"])


def detect_local_base_model_cache(backbone: str, base_model_loc: str = "") -> Tuple[bool, str]:
    """Fast disk-only check returning ``(is_cached, resolved_path)`` for a base model."""
    bb = normalize_backbone_name(backbone)
    spec = BASE_MODEL_SPECS.get(bb)
    if not spec:
        return False, ""

    if base_model_loc:
        expanded = os.path.abspath(os.path.expanduser(base_model_loc))
        base = os.path.dirname(expanded) if os.path.isfile(expanded) else expanded
        cur = base
        for _ in range(4):
            if _is_complete_base_dir(bb, cur):
                return True, cur
            parent = os.path.dirname(cur)
            if not parent or parent == cur:
                break
            cur = parent

    if bb == "esmc_6b":
        env_dir = os.environ.get("ESMC6B_DIR", "").strip()
        if env_dir and _is_complete_esmc_6b_dir(os.path.expanduser(env_dir)):
            return True, os.path.abspath(os.path.expanduser(env_dir))
        direct = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "esmc-6b-2024-12")
        if _is_complete_esmc_6b_dir(direct):
            return True, os.path.abspath(direct)

    hub_roots: List[str] = []
    for env_k, suffix in (("HF_HUB_CACHE", ""), ("HF_HOME", "hub")):
        v = os.environ.get(env_k, "").strip()
        if v:
            p = os.path.join(os.path.expanduser(v), suffix) if suffix else os.path.expanduser(v)
            if p not in hub_roots:
                hub_roots.append(p)
    default_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    if default_hub not in hub_roots:
        hub_roots.append(default_hub)

    repo_ids = (spec["repo_id"],) + tuple(spec.get("alt_repo_ids", ()))
    for root in hub_roots:
        for repo_id in repo_ids:
            snaps = os.path.join(root, f"models--{repo_id.replace('/', '--')}", "snapshots")
            if not os.path.isdir(snaps):
                continue
            try:
                entries = [
                    os.path.join(snaps, name)
                    for name in os.listdir(snaps)
                    if os.path.isdir(os.path.join(snaps, name))
                ]
                entries.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            except OSError:
                continue
            for cand in entries:
                if _is_complete_base_dir(bb, cand):
                    return True, os.path.abspath(cand)

    return False, ""


def group_hf_lora_files(file_list: Sequence[str], repo_id: str = DEFAULT_HF_LORA_REPO) -> List[Dict[str, Any]]:
    """Group HuggingFace repo checkpoint files (``.safetensors`` / ``.ckpt``) and sibling ``hparams.yaml`` by subfolder."""
    by_folder: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"seeds": [], "has_hparams": False, "has_readme": False})
    for raw in file_list:
        rel = str(raw).strip().lstrip("/")
        if not rel:
            continue
        parts = rel.rsplit("/", 1)
        folder, fname = (parts[0], parts[1]) if len(parts) == 2 else ("", parts[0])
        lower = fname.lower()
        if lower.endswith(_CKPT_EXTS):
            by_folder[folder]["seeds"].append(fname)
        elif lower == "hparams.yaml":
            by_folder[folder]["has_hparams"] = True
        elif lower == "readme.md":
            by_folder[folder]["has_readme"] = True

    def _nat_key(s: str):
        return tuple(int(p) if p.isdigit() else p for p in _NAT_SORT_RE.split(s.lower()))

    groups: List[Dict[str, Any]] = []
    repo_short = repo_id.split("/")[-1] if "/" in repo_id else repo_id
    for folder in sorted(by_folder.keys(), key=lambda f: (f != "", f.lower())):
        info = by_folder[folder]
        seeds = sorted(info["seeds"], key=_nat_key)
        if not seeds:
            continue
        if folder:
            label = f"{folder} ({len(seeds)} seed{'s' if len(seeds) != 1 else ''})"
            default_local_subdir = os.path.join(repo_short, folder)
        else:
            label = f"{repo_id} — Root ({len(seeds)} seed{'s' if len(seeds) != 1 else ''})"
            default_local_subdir = repo_short
        groups.append({
            "repo_id": repo_id,
            "subfolder": folder,
            "label": label,
            "seeds": seeds,
            "has_hparams": bool(info["has_hparams"]),
            "has_readme": bool(info["has_readme"]),
            "default_local_subdir": default_local_subdir,
        })
    return groups


def fetch_hf_lora_catalog(
    repo_id: str = DEFAULT_HF_LORA_REPO,
    token: str = "",
    timeout: float = 6.0,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query the public HuggingFace Hub API via stdlib urllib to list LoRA checkpoint bundles in ``repo_id``."""
    clean_repo = (repo_id or "").strip().strip("/")
    if not clean_repo or "/" not in clean_repo:
        return [], "Repository ID must be in 'owner/name' format (e.g. sareeves96/esm-msr)."

    encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in clean_repo.split("/"))
    url = f"https://huggingface.co/api/models/{encoded}"
    headers = {"User-Agent": "ChimeraX-ESM-MSR/0.5"}
    tok = (token or os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    req = urllib.request.Request(url, headers=headers)
    try:
        ssl_ctx = None
        try:
            import ssl
            try:
                import certifi  # type: ignore

                ssl_ctx = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                ssl_ctx = ssl.create_default_context()
        except Exception:
            ssl_ctx = None
        open_kw = {"timeout": float(timeout)}
        if ssl_ctx is not None:
            open_kw["context"] = ssl_ctx
        with urllib.request.urlopen(req, **open_kw) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        siblings = payload.get("siblings") or []
        files = [s.get("rfilename", "") for s in siblings if isinstance(s, dict) and s.get("rfilename")]
        groups = group_hf_lora_files(files, repo_id=clean_repo)
        if not groups:
            return [], f"No .safetensors or .ckpt checkpoint files found in '{clean_repo}'."
        return groups, None
    except Exception as exc:
        if clean_repo.lower() == DEFAULT_HF_LORA_REPO.lower():
            fallback = group_hf_lora_files(
                [
                    "hparams.yaml",
                    "lora_seed1.safetensors",
                    "lora_seed2.safetensors",
                    "lora_seed3.safetensors",
                    "esmc-600m/hparams.yaml",
                    "esmc-600m/lora_seed1.safetensors",
                    "esmc-600m/lora_seed2.safetensors",
                    "esmc-600m/lora_seed3.safetensors",
                    "esmc-6b/hparams.yaml",
                    "esmc-6b/lora_seed1.safetensors",
                    "esmc-6b/lora_seed2.safetensors",
                    "esmc-6b/lora_seed3.safetensors",
                ],
                repo_id=DEFAULT_HF_LORA_REPO,
            )
            return fallback, f"Offline/network fallback ({exc}); showing default {DEFAULT_HF_LORA_REPO} bundles."
        return [], f"Could not query HuggingFace repo '{clean_repo}': {exc}"


def parse_download_done_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse a ``[DOWNLOAD_DONE] {...}`` JSON status line emitted by ``esm_msr.downloads``."""
    if not line or DOWNLOAD_DONE_PREFIX not in line:
        return None
    raw = line.split(DOWNLOAD_DONE_PREFIX, 1)[1].strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Install-location scraping, bundled Python detection & GUI env-setup helpers
# ---------------------------------------------------------------------------

SETUP_PROGRESS_PREFIX = "[ESM_MSR_SETUP_PROGRESS]"
SETUP_DONE_PREFIX = "[ESM_MSR_SETUP_DONE]"
WORKER_EVENT_PREFIX = "[ESM_MSR_WORKER_EVENT]"
AUTO_PORTABLE_PYTHON_SENTINEL = "__AUTO_PORTABLE_PYTHON_311__"
PORTABLE_PYTHON_RELEASE_TAG = "20261215"
PORTABLE_PYTHON_VERSION = "3.11.18"

# Official Astral python-build-standalone CPython 3.11.18 (install_only_stripped) relocatable builds.
# Used automatically whenever ChimeraX's own bundled Python is outside 3.11-3.12 (e.g. ChimeraX 1.13+
# shipping Python 3.14) so users still never need a system Python, Conda, or Xcode Developer Tools.
PORTABLE_PYTHON_ASSETS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("Darwin", "arm64"): {
        "triple": "aarch64-apple-darwin",
        "filename": "cpython-3.11.18+20261215-aarch64-apple-darwin-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz",
        "sha256": "4532afc17efb9c01267f8ff8e691b5cbd7479e5dfa77c8987043c8d6124af2c8",
        "size_mb": 24.5,
    },
    ("Darwin", "x86_64"): {
        "triple": "x86_64-apple-darwin",
        "filename": "cpython-3.11.18+20261215-x86_64-apple-darwin-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-apple-darwin-install_only_stripped.tar.gz",
        "sha256": "56b1ed9e7e9a6b70e827026058a0fdba5bbaab843df22d0da376a05a99feea15",
        "size_mb": 24.3,
    },
    ("Windows", "x86_64"): {
        "triple": "x86_64-pc-windows-msvc",
        "filename": "cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
        "sha256": "6d08094757f2f7a0dc7bd6f64bdbd4cab2210c4ba203344cd496b1d506c0379e",
        "size_mb": 25.5,
    },
    ("Windows", "arm64"): {
        "triple": "aarch64-pc-windows-msvc",
        "filename": "cpython-3.11.18+20261215-aarch64-pc-windows-msvc-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-pc-windows-msvc-install_only_stripped.tar.gz",
        "sha256": "f4ae5677af32e6f636cfd6d28ec94a1a813c31b2d0761c0c717547a5efd7ad0e",
        "size_mb": 24.5,
    },
    ("Linux", "x86_64"): {
        "triple": "x86_64-unknown-linux-gnu",
        "filename": "cpython-3.11.18+20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "sha256": "5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3",
        "size_mb": 28.5,
    },
    ("Linux", "arm64"): {
        "triple": "aarch64-unknown-linux-gnu",
        "filename": "cpython-3.11.18+20261215-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz",
        "sha256": "d7724ebe89a9e37ebd1e973f618c691dc434dd588994b41847215689a2e3bba0",
        "size_mb": 28.9,
    },
}


def _normalize_arch_name(machine_name: Optional[str] = None) -> str:
    m = (machine_name or platform.machine() or "").strip().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64", "x64"):
        return "x86_64"
    return m


def get_portable_python_asset(
    system_name: Optional[str] = None,
    machine_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return pinned portable CPython 3.11 download metadata for the given OS/CPU, or None."""
    sys_name = system_name or platform.system()
    arch = _normalize_arch_name(machine_name)
    asset = PORTABLE_PYTHON_ASSETS.get((sys_name, arch))
    return dict(asset) if asset is not None else None


def default_portable_python_dir() -> str:
    """Return the user cache directory for auto-downloaded standalone CPython 3.11."""
    return os.path.normpath(
        os.path.join(
            os.path.expanduser("~"),
            ".esm_msr",
            "portable_python",
            f"cpython-{PORTABLE_PYTHON_VERSION}+{PORTABLE_PYTHON_RELEASE_TAG}",
        )
    )


def find_cached_portable_python(cache_dir: Optional[str] = None) -> Optional[str]:
    """Return path to an already-extracted portable Python 3.11 interpreter, or None."""
    root = os.path.expanduser(cache_dir) if cache_dir else default_portable_python_dir()
    for rel in (
        os.path.join("python", "python.exe"),
        os.path.join("python", "bin", "python3.11"),
        os.path.join("python", "bin", "python3"),
        os.path.join("python", "bin", "python"),
    ):
        cand = os.path.join(root, rel)
        if os.path.isfile(cand):
            return os.path.normpath(os.path.abspath(cand))
    return None

_BUNDLE_DIST_NAMES = ("ChimeraX-ESM-MSR", "chimerax-esm-msr", "ChimeraX_ESM_MSR")

PYTORCH_BACKENDS: Dict[str, Dict[str, Any]] = {
    "cu128": {
        "key": "cu128",
        "label": "NVIDIA GPU — CUDA 12.8 (RTX 50/40/30/20, driver ≥ 570)",
        "index_url": "https://download.pytorch.org/whl/cu128",
        "approx_size": "~2.8 GB",
        "is_cuda": True,
    },
    "cu126": {
        "key": "cu126",
        "label": "NVIDIA GPU — CUDA 12.6 (RTX 40/30/20, driver ≥ 525)",
        "index_url": "https://download.pytorch.org/whl/cu126",
        "approx_size": "~2.7 GB",
        "is_cuda": True,
    },
    "cu124": {
        "key": "cu124",
        "label": "NVIDIA GPU — CUDA 12.4 (Older NVIDIA driver)",
        "index_url": "https://download.pytorch.org/whl/cu124",
        "approx_size": "~2.6 GB",
        "is_cuda": True,
    },
    "cpu": {
        "key": "cpu",
        "label": "CPU-only (Lightweight, no NVIDIA GPU required)",
        "index_url": "https://download.pytorch.org/whl/cpu",
        "approx_size": "~450 MB",
        "is_cuda": False,
    },
    "pypi": {
        "key": "pypi",
        "label": "Standard PyPI PyTorch (macOS CPU; experimental MPS)",
        "index_url": "",
        "approx_size": "~500 MB",
        "is_cuda": False,
    },
}


def is_valid_esm_msr_repo(path: str) -> bool:
    """Return True if ``path`` looks like an esm-msr repository root."""
    if not path or not str(path).strip():
        return False
    p = os.path.expanduser(str(path).strip())
    return os.path.isfile(os.path.join(p, "src", "esm_msr", "inference.py"))


def find_repo_root_from_path(start_path: str, max_levels: int = 5) -> Optional[str]:
    """Walk up from a file or directory path to locate the enclosing esm-msr repository root."""
    if not start_path or not str(start_path).strip():
        return None
    cur = os.path.normpath(os.path.abspath(os.path.expanduser(str(start_path).strip())))
    if os.path.isfile(cur) or cur.lower().endswith((".whl", ".py", ".xml", ".json", ".toml")):
        cur = os.path.dirname(cur)
    for _ in range(max(1, int(max_levels)) + 1):
        if is_valid_esm_msr_repo(cur):
            return os.path.normpath(cur)
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        cur = parent
    return None


def parse_direct_url_to_path(direct_url_text: str) -> Optional[str]:
    """Extract a local filesystem path from PEP 610 ``direct_url.json`` contents (``file://`` URLs)."""
    if not direct_url_text or not str(direct_url_text).strip():
        return None
    try:
        payload = json.loads(direct_url_text)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    url = str(payload.get("url") or "").strip()
    if not url or not url.lower().startswith("file://"):
        return None
    parsed = urllib.parse.urlparse(url)
    raw_path = urllib.parse.unquote(parsed.path or "")
    # Handle Windows file:///C:/... URLs cleanly even when parsed on POSIX (for cross-platform tests)
    if re.match(r"^/[A-Za-z]:/", raw_path):
        win_path = raw_path[1:]
        return win_path.replace("/", "\\") if os.name == "nt" else win_path
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        if os.name == "nt":
            return "\\\\" + parsed.netloc + raw_path.replace("/", "\\")
        return f"//{parsed.netloc}{raw_path}"
    try:
        local = urllib.request.url2pathname(parsed.path or "")
    except Exception:
        local = raw_path
    return local or None


def detect_installed_base_repo(
    module_file: Optional[str] = None,
    extra_search_roots: Optional[Sequence[str]] = None,
    dist_direct_url_text: Optional[str] = None,
) -> Tuple[str, str]:
    """Locate the esm-msr repository root automatically from bundle install metadata or common paths.

    Returns ``(repo_path, source_label)`` or ``("", "")`` when not found.
    Checks in strict priority order:
      1. Ancestors of ``module_file`` (editable / live-source checkout).
      2. PEP 610 ``direct_url.json`` recorded by ``devel install`` / ``pip install`` of the wheel.
      3. Direct scan of ``chimerax_esm_msr*.dist-info/direct_url.json`` across ``sys.path``.
      4. Fast non-recursive check of common local checkout / Downloads folders.
    """
    # 1. Editable / live-source install
    if module_file:
        repo = find_repo_root_from_path(module_file, max_levels=4)
        if repo:
            return repo, "editable/source checkout"

    # 2. Explicit or installed PEP 610 direct_url.json (written automatically by ChimeraX `devel install`)
    direct_texts: List[str] = []
    if dist_direct_url_text is not None:
        direct_texts.append(dist_direct_url_text)
    else:
        for dist_name in _BUNDLE_DIST_NAMES:
            try:
                dist = importlib.metadata.distribution(dist_name)
                txt = dist.read_text("direct_url.json")
                if txt:
                    direct_texts.append(txt)
                    break
            except Exception:
                continue

        # 3. Fallback scan of dist-info folders on sys.path (e.g. non-standard site-packages)
        if not direct_texts:
            for sp in list(sys.path):
                if not sp or not os.path.isdir(sp):
                    continue
                for di in glob.glob(os.path.join(sp, "*esm_msr*.dist-info", "direct_url.json")):
                    try:
                        with open(di, "r", encoding="utf-8", errors="ignore") as fh:
                            txt = fh.read()
                        if txt:
                            direct_texts.append(txt)
                    except OSError:
                        pass

    for txt in direct_texts:
        local_path = parse_direct_url_to_path(txt)
        if local_path:
            repo = find_repo_root_from_path(local_path, max_levels=5)
            if repo:
                return repo, "ChimeraX bundle install location (direct_url.json)"

    # 4. Fast non-recursive scan of standard user folders (cwd, ~, Downloads, Documents, Desktop)
    candidates: List[str] = []
    if extra_search_roots:
        candidates.extend(str(r) for r in extra_search_roots if r)
    else:
        home = os.path.expanduser("~")
        try:
            cwd = os.getcwd()
            if cwd:
                candidates.append(cwd)
        except OSError:
            pass
        for name in ("esm-msr", "esm-msr-main", "esm-msr-public"):
            candidates.append(os.path.join(home, name))
        for parent_name in ("Downloads", "Documents", "Desktop", "repos", "projects", "code", "workspace", "playground"):
            pdir = os.path.join(home, parent_name)
            if os.path.isdir(pdir):
                for pat in ("esm-msr*", "ESM-MSR*"):
                    candidates.extend(sorted(glob.glob(os.path.join(pdir, pat))))

    for cand in candidates:
        repo = find_repo_root_from_path(cand, max_levels=2)
        if repo:
            return repo, "local directory scan"

    return "", ""


def _probe_python_version(
    exe_path: str,
    timeout: float = 3.0,
    system_name: Optional[str] = None,
) -> Optional[Tuple[int, int, int]]:
    """Return ``(major, minor, micro)`` for a python executable, or None if invalid/inaccessible/stub."""
    if not exe_path or not os.path.isfile(exe_path) or is_os_stub_python(exe_path, system_name=system_name):
        return None
    try:
        kw: Dict[str, Any] = {"capture_output": True, "text": True, "timeout": float(timeout)}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            [exe_path, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"],
            **kw,
        )
        if res.returncode != 0:
            return None
        parts = res.stdout.strip().splitlines()[-1].strip().split(".")
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) >= 3 else 0)
    except Exception:
        pass
    return None


def detect_chimerax_python(
    prefix: Optional[str] = None,
    base_prefix: Optional[str] = None,
    executable: Optional[str] = None,
    version_info: Optional[Tuple[int, int, int]] = None,
    system_name: Optional[str] = None,
    allow_any_version: bool = False,
) -> Optional[Tuple[str, Tuple[int, int, int]]]:
    """Locate ChimeraX's own bundled Python interpreter (returns ``(path, version)``).

    By default (``allow_any_version=False``) returns ``None`` if ChimeraX's bundled Python is
    outside ``3.11–3.12`` (e.g. ChimeraX 1.13+ shipping Python 3.14). Pass ``allow_any_version=True``
    to locate ChimeraX's interpreter regardless of minor version (used to launch the pure-stdlib
    ``setup_env.py --download_portable_python`` bootstrapper).

    Inside ChimeraX, ``sys.executable`` points to the ``ChimeraX`` launcher binary (e.g.
    ``ChimeraX.app/Contents/MacOS/ChimeraX`` on macOS, ``/usr/lib/ucsf-chimerax/bin/ChimeraX`` on
    Linux, or ``ChimeraX\\bin\\ChimeraX.exe`` on Windows), while the bundled Python interpreter lives at:
      - macOS: ``ChimeraX.app/Contents/bin/python3.x`` (or ``Contents/Library/Frameworks/Python.framework/...``)
      - Linux: ``<prefix>/bin/python3.x``
      - Windows: ``<prefix>/python.exe`` or ``<prefix>/bin/python.exe``
    """
    ver = version_info if version_info is not None else tuple(sys.version_info[:3])
    if not allow_any_version and not (ver[0] == 3 and 11 <= ver[1] < 13):
        return None
    if ver[0] < 3:
        return None

    sys_name = system_name or platform.system()
    maj_min = f"{ver[0]}.{ver[1]}"
    candidates: List[str] = []

    # 1. ChimeraX's own official cross-platform locator when running inside ChimeraX (no overrides)
    if prefix is None and base_prefix is None and executable is None:
        try:
            from chimerax.core.python_utils import chimerax_python_executable

            cx_official = chimerax_python_executable()
            if cx_official:
                candidates.append(os.path.normpath(cx_official))
        except Exception:
            pass

    # 2. Derive bundled Python from sys.executable (handles macOS ChimeraX.app/Contents/MacOS/ChimeraX!)
    exe = executable if executable is not None else sys.executable
    if exe:
        exe_variants = [os.path.normpath(exe)]
        try:
            if os.path.exists(exe_variants[0]):
                rp = os.path.realpath(exe_variants[0])
                if rp not in exe_variants:
                    exe_variants.insert(0, rp)
        except OSError:
            pass

        for exe_path in exe_variants:
            exe_dir = os.path.dirname(exe_path)
            exe_parent = os.path.dirname(exe_dir)
            exe_base_low = os.path.basename(exe_path).lower()
            exe_dir_low = exe_dir.replace("\\", "/").rstrip("/").lower()
            # Avoid guessing /usr/bin/python3 from a /usr/bin/chimerax wrapper symlink
            if exe_dir_low not in ("/usr/bin", "/bin", "/usr/local/bin"):
                # macOS ChimeraX.app/Contents/MacOS/ChimeraX -> Contents/bin/python3.11 & Framework bin
                if os.path.basename(exe_dir).lower() == "macos" or ".app" in exe_path.lower():
                    candidates.extend([
                        os.path.join(exe_parent, "bin", f"python{maj_min}"),
                        os.path.join(exe_parent, "bin", "python3"),
                        os.path.join(
                            exe_parent,
                            "Library",
                            "Frameworks",
                            "Python.framework",
                            "Versions",
                            maj_min,
                            "bin",
                            f"python{maj_min}",
                        ),
                    ])
                # Sibling python binary (Linux/Windows bin/ or macOS Contents/bin/)
                candidates.extend([
                    os.path.join(exe_dir, "python.exe"),
                    os.path.join(exe_dir, f"python{maj_min}"),
                    os.path.join(exe_dir, "python3"),
                ])
            if exe_base_low.startswith("python") and "chimerax" not in exe_base_low:
                candidates.append(exe_path)

    # 3. Derive bundled Python from sys.prefix / sys.base_prefix
    prefixes: List[str] = []
    for p in (
        prefix if prefix is not None else sys.prefix,
        base_prefix if base_prefix is not None else getattr(sys, "base_prefix", ""),
    ):
        if p and p not in prefixes:
            prefixes.append(os.path.normpath(p))

    for pref in prefixes:
        candidates.extend([
            os.path.join(pref, "python.exe"),
            os.path.join(pref, "bin", "python.exe"),
            os.path.join(pref, "bin", f"python{maj_min}"),
            os.path.join(pref, "bin", "python3"),
            os.path.join(pref, "bin", "python"),
        ])

    seen: Set[str] = set()
    for cand in candidates:
        norm = os.path.normpath(os.path.abspath(cand))
        if norm in seen:
            continue
        seen.add(norm)
        base_low = os.path.basename(norm).lower()
        if "chimerax" in base_low:
            continue
        if is_os_stub_python(norm, system_name=sys_name):
            continue
        if os.path.isfile(norm):
            return norm, (int(ver[0]), int(ver[1]), int(ver[2]))
    return None


def discover_base_pythons(
    system_name: Optional[str] = None,
    machine_name: Optional[str] = None,
    portable_cache_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Discover compatible Python 3.11–3.12 interpreters capable of creating ``msr_venv``.

    Priority order:
      1. ChimeraX's own bundled Python when it is 3.11 or 3.12 (0 MB extra download).
      2. Already-cached standalone Portable Python 3.11.18 (0 MB extra download).
      3. Built-in auto-download of standalone Portable Python 3.11.18 (~25 MB) — placed #1
         (Recommended) whenever ChimeraX bundles an incompatible Python version (such as
         ChimeraX 1.13+ shipping Python 3.14), so users still need zero system Python or terminal.
      4. Non-stub standalone Python 3.11–3.12 interpreters (Homebrew, python.org, Windows, Conda).
    Never probes macOS ``/usr/bin/python*`` (Apple Command Line Tools stub) or Windows Store
    ``WindowsApps\\python*.exe`` aliases.
    """
    sys_name = system_name or platform.system()
    found: List[Dict[str, Any]] = []
    seen_real: Set[str] = set()

    def _add(
        exe_path: str,
        ver: Tuple[int, int, int],
        source: str,
        is_bundled: bool = False,
        is_portable: bool = False,
    ) -> None:
        if not (ver[0] == 3 and 11 <= ver[1] < 13):
            return
        real = os.path.realpath(exe_path)
        if real in seen_real:
            return
        seen_real.add(real)
        ver_str = f"{ver[0]}.{ver[1]}.{ver[2]}"
        label = f"{source} (Python {ver_str}) — {exe_path}"
        found.append({
            "path": os.path.normpath(os.path.abspath(exe_path)),
            "version": ver,
            "version_str": ver_str,
            "source": source,
            "is_bundled": is_bundled,
            "is_portable": is_portable,
            "is_portable_auto": False,
            "label": label,
        })

    # 1. ChimeraX bundled Python (preferred whenever 3.11–3.12: zero extra download!)
    cx_py = detect_chimerax_python(system_name=sys_name)
    cx_any = cx_py if cx_py is not None else detect_chimerax_python(system_name=sys_name, allow_any_version=True)
    if cx_py is not None:
        _add(cx_py[0], cx_py[1], "ChimeraX bundled Python (Recommended)", is_bundled=True)

    # 2. Already-cached standalone Portable Python 3.11.18
    cached_portable = find_cached_portable_python(cache_dir=portable_cache_dir)
    if cached_portable:
        parts = tuple(int(x) for x in PORTABLE_PYTHON_VERSION.split(".")[:3])
        src_lbl = (
            "Portable Python 3.11 (Recommended, cached)"
            if cx_py is None
            else "Portable Python 3.11 (cached)"
        )
        _add(cached_portable, parts, src_lbl, is_portable=True)

    # 3. Auto-downloadable standalone Portable Python 3.11.18 (Astral python-build-standalone)
    portable_asset = get_portable_python_asset(system_name=sys_name, machine_name=machine_name)
    portable_auto_entry: Optional[Dict[str, Any]] = None
    if portable_asset is not None and not cached_portable:
        size_mb = portable_asset.get("size_mb", 25.0)
        cx_note = ""
        if cx_py is None and cx_any is not None:
            cx_v = cx_any[1]
            cx_note = f"; ChimeraX uses Python {cx_v[0]}.{cx_v[1]}"
        rec_tag = "Recommended — " if cx_py is None else ""
        portable_auto_entry = {
            "path": AUTO_PORTABLE_PYTHON_SENTINEL,
            "version": tuple(int(x) for x in PORTABLE_PYTHON_VERSION.split(".")[:3]),
            "version_str": PORTABLE_PYTHON_VERSION,
            "source": "Portable Python 3.11 (auto-download)",
            "is_bundled": False,
            "is_portable": True,
            "is_portable_auto": True,
            "size_mb": size_mb,
            "label": (
                f"Auto-download Portable Python {PORTABLE_PYTHON_VERSION} "
                f"({rec_tag}~{size_mb:.0f} MB{cx_note})"
            ),
        }
        # Make auto-download #1 whenever ChimeraX's own Python isn't 3.11-3.12 (e.g. ChimeraX 1.13 / Python 3.14)!
        if cx_py is None:
            found.append(portable_auto_entry)

    # 4. Standalone Python 3.11 / 3.12 on PATH or standard install folders (skipping OS stubs!)
    raw_cands: List[Tuple[str, str]] = []
    for name in ("python3.11", "python3.12", "python3", "python"):
        hit = shutil.which(name)
        if hit and not is_os_stub_python(hit, system_name=sys_name):
            raw_cands.append((hit, "System PATH"))

    home = os.path.expanduser("~")
    if sys_name == "Windows":
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            for tag in ("Python311", "Python312"):
                raw_cands.append((os.path.join(local_app, "Programs", "Python", tag, "python.exe"), "Windows Python"))
        for tag in ("Python311", "Python312"):
            raw_cands.append((os.path.join("C:\\", tag, "python.exe"), "Windows Python"))
    elif sys_name == "Darwin":
        for p in (
            "/opt/homebrew/bin/python3.11",
            "/opt/homebrew/bin/python3.12",
            "/usr/local/bin/python3.11",
            "/usr/local/bin/python3.12",
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11",
            "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12",
        ):
            raw_cands.append((p, "macOS Python"))

    for root in (
        os.path.join(home, "miniconda3"),
        os.path.join(home, "miniforge3"),
        os.path.join(home, "mambaforge"),
        os.path.join(home, "anaconda3"),
    ):
        py_c = _find_python_in_env_dir(root)
        if py_c:
            raw_cands.append((py_c, "Conda base"))

    for cand, src in raw_cands:
        if not cand or not os.path.isfile(cand) or is_os_stub_python(cand, system_name=sys_name):
            continue
        real = os.path.realpath(cand)
        if real in seen_real:
            continue
        ver = _probe_python_version(cand, system_name=sys_name)
        if ver is not None:
            _add(cand, ver, src, is_bundled=False)

    # Keep auto-download portable Python available as an explicit fallback option even when a local 3.11 exists
    if portable_auto_entry is not None and cx_py is not None:
        found.append(portable_auto_entry)

    return found


def detect_pytorch_backend_recommendation(
    *,
    system_name: Optional[str] = None,
    machine_name: Optional[str] = None,
    nvidia_smi_output: Optional[str] = None,
) -> Dict[str, Any]:
    """Recommend the best PyTorch wheel backend (``cu128``/``cu126``/``cu124``/``cpu``/``pypi``) for this host."""
    sys_name = system_name or platform.system()
    mach = (machine_name or platform.machine() or "").lower()

    if sys_name == "Darwin":
        is_arm = mach in ("arm64", "aarch64")
        hw_summary = (
            "Apple Silicon Mac (defaulting to CPU for ESM3 stability)"
            if is_arm
            else "Intel Mac (CPU mode; numpy<2.0, pdbfixer skipped)"
        )
        return {
            "backend": "pypi",
            "hardware_summary": hw_summary,
            "gpu_name": "",
            "driver_version": "",
            "recommended_device": "cpu",
            "recommended_dtype": "float32",
            "available_backends": ["pypi"],
        }

    # Probe NVIDIA GPU via nvidia-smi unless output was supplied (e.g. unit tests)
    smi_out = nvidia_smi_output
    if smi_out is None:
        smi_exe = shutil.which("nvidia-smi")
        if not smi_exe and sys_name == "Windows":
            for cand in (
                os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
                os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
            ):
                if os.path.isfile(cand):
                    smi_exe = cand
                    break
        if smi_exe:
            try:
                kw: Dict[str, Any] = {"capture_output": True, "text": True, "timeout": 2.5}
                if os.name == "nt":
                    kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                r = subprocess.run(
                    [smi_exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    **kw,
                )
                if r.returncode == 0 and r.stdout.strip():
                    smi_out = r.stdout.strip()
            except Exception:
                smi_out = ""
        else:
            smi_out = ""

    gpu_name = ""
    driver_str = ""
    driver_major = 0.0
    if smi_out and smi_out.strip():
        first_line = smi_out.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if parts:
            gpu_name = parts[0]
        if len(parts) >= 2:
            driver_str = parts[1]
            m = re.match(r"(\d+(?:\.\d+)?)", driver_str)
            if m:
                try:
                    driver_major = float(m.group(1))
                except ValueError:
                    driver_major = 0.0

    avail = ["cu128", "cu126", "cu124", "cpu"]
    if gpu_name:
        is_blackwell = bool(re.search(r"\b(50[5-9]0|RTX\s+PRO\s+6000|B[12]00|GB200)\b", gpu_name, re.IGNORECASE))
        if is_blackwell or driver_major >= 570.0 or driver_major == 0.0:
            rec_backend = "cu128"
        elif driver_major >= 525.0:
            rec_backend = "cu126"
        else:
            rec_backend = "cu124"
        drv_txt = f" (driver {driver_str})" if driver_str else ""
        return {
            "backend": rec_backend,
            "hardware_summary": f"Detected NVIDIA GPU: {gpu_name}{drv_txt}",
            "gpu_name": gpu_name,
            "driver_version": driver_str,
            "recommended_device": "cuda",
            "recommended_dtype": "bfloat16",
            "available_backends": avail,
        }

    return {
        "backend": "cpu",
        "hardware_summary": f"No NVIDIA GPU detected on {sys_name} — recommending lightweight CPU-only PyTorch",
        "gpu_name": "",
        "driver_version": "",
        "recommended_device": "cpu",
        "recommended_dtype": "float32",
        "available_backends": avail,
    }


def parse_setup_progress_line(line: str) -> Optional[Tuple[int, str]]:
    """Parse ``[ESM_MSR_SETUP_PROGRESS] <pct> <message>`` emitted by ``setup_env.py``."""
    if not line or SETUP_PROGRESS_PREFIX not in line:
        return None
    tail = line.split(SETUP_PROGRESS_PREFIX, 1)[1].strip()
    m = re.match(r"^(\d{1,3})\s*(.*)$", tail)
    if not m:
        return None
    pct = max(0, min(100, int(m.group(1))))
    return pct, m.group(2).strip()


def parse_setup_done_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse ``[ESM_MSR_SETUP_DONE] {...}`` JSON status line emitted by ``setup_env.py``."""
    if not line or SETUP_DONE_PREFIX not in line:
        return None
    raw = line.split(SETUP_DONE_PREFIX, 1)[1].strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def parse_worker_event_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse ``[ESM_MSR_WORKER_EVENT] {...}`` JSON event line emitted by ``model_worker.py``."""
    if not line or WORKER_EVENT_PREFIX not in line:
        return None
    raw = line.split(WORKER_EVENT_PREFIX, 1)[1].strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None
