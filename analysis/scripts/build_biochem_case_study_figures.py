#!/usr/bin/env python3
"""Resurrected biochemical residue, pair, and epistasis preference case study (2D1U + 33-domain test set).

Builds five draft supplementary figures (saved as PNG + PDF with companion plain-text
annotations and summary source CSV) from GPU-screened predictions in
``<MSR_ROOT>/external_results/case_study_2d1u/``, existing MegaScale test-set runs,
and MegaScale train/test PDB contact measurements:

  1. ``_biochem_case_study_2d1u_singles`` (2x2):
       a. 20x20 grouped WT->MT single-mutation matrix: MegaScale test Experimental
       b. 20x20 grouped WT->MT single-mutation matrix: MegaScale test ESM-MSR (latent)
       c. 20x20 grouped WT->MT delta matrix: ESM-MSR (Tobit-linked) - Experimental
       d. 20x20 grouped WT->MT single-mutation matrix: 2D1U ESM-MSR (latent, 3-seed mean)
  2. ``_biochem_case_study_2d1u_epi_rings`` (2x2, 2D1U <= 8 A beyond-global residuals):
       a. 2D1U ESM-MSR WT-WT double-Ala/Ala->Gly epistasis residual
       b. 2D1U ESM3-small-open WT-WT double-Ala/Ala->Gly epistasis residual
       c. 2D1U ESM-MSR all-mutant MT-pair beyond-global epistasis residual
       d. 2D1U ESM3-small-open all-mutant MT-pair beyond-global epistasis residual
  3. ``_biochem_case_study_megascale_epi_rings`` (2x2, held-out test sets):
       a. 33 test domains ESM-MSR WT-WT double-Ala/Ala->Gly epistasis residual (<= 8 A, 199/210 pairs)
       b. 33 test domains ESM3-small-open WT-WT double-Ala/Ala->Gly epistasis residual (<= 8 A)
       c. MegaScale test ESM-MSR measured MT-pair beyond-global epistasis (15,414 doubles, 210/210 pairs)
       d. MegaScale test Experimental measured MT-pair saturation-corrected epistasis (210/210 pairs)
  4. ``_biochem_case_study_distance_decay`` (1x2, 2D1U uniform distance sample):
       a. 2D1U uniform all-mutant sample (20/pair across 2,485 pairs = 49,700) ESM-MSR
       b. 2D1U uniform all-mutant sample (49,700 doubles) ESM3-small-open
  5. ``_biochem_case_study_megascale_dist_epi`` (2x2, measured MegaScale train vs. test):
       a. Unique position-pair closest heavy-atom distance distribution (Train vs. Test)
       b. Saturation-corrected (and raw) epistasis distribution (Train vs. Test)
       c. MegaScale Train saturation-corrected epistasis vs. closest heavy-atom distance
       d. MegaScale Test saturation-corrected epistasis vs. closest heavy-atom distance
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / "src"), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import data as msr_data  # noqa: E402
from msr_analysis import epistasis as EPI  # noqa: E402
from msr_analysis import style  # noqa: E402
from msr_analysis import tobit  # noqa: E402
from esm_msr import epi_metrics as E  # noqa: E402
from msr_analysis.paths import (  # noqa: E402
    DATA_DIR,
    MSR_ROOT,
    SUPPLEMENTARY_FIGS_DIR,
    TSUBOYAMA_PDB_DIR,
    atomic_to_csv,
    atomic_write_text,
)

# Canonical 5-group biochemical ordering preserved from the original analysis
BIOCHEM_CATEGORIES: list[tuple[str, list[str], object]] = [
    ("Hydrophobic", ["A", "V", "L", "I", "M", "F", "W", "P", "G"], plt.cm.Blues),
    ("Polar", ["S", "T", "Y", "N", "Q"], plt.cm.Greens),
    ("Positive", ["R", "H", "K"], plt.cm.Reds),
    ("Negative", ["D", "E"], plt.cm.Purples),
    ("Special", ["C"], plt.cm.Wistia),
]

ORDERED_AAS: list[str] = [aa for _cat, aas, _cmap in BIOCHEM_CATEGORIES for aa in aas]
GROUP_BOUNDS: list[int] = []
_cum = 0
for _cat, _aas, _cmap in BIOCHEM_CATEGORIES[:-1]:
    _cum += len(_aas)
    GROUP_BOUNDS.append(_cum)

PINK_PURPLE_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "PinkPurple", ["#f3e5f5", "#8e24aa", "#1a001e"]
)


def _read_screen_table(screen_dir: Path, stem: str) -> pd.DataFrame:
    """Load `<stem>.parquet` or `<stem>.csv.gz` transparently."""
    for ext in (".parquet", ".csv.gz", ".csv"):
        p = screen_dir / f"{stem}{ext}"
        if p.is_file():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(f"Could not find {stem}.parquet or {stem}.csv.gz in {screen_dir}")


def _load_seeded_screen(screen_dir: Path, dataset: str, seeds: tuple[int, ...] = (1, 2, 3)) -> pd.DataFrame:
    """Load and average 3-seed ESM-MSR predictions on a screening dataset."""
    import warnings
    dfs = [_read_screen_table(screen_dir, f"{dataset}_esm_msr_s{s}") for s in seeds]
    base = dfs[0].copy()
    score_cols = ["wt_lora_pred", "mt_lora_pred", "combined_pred", "combined_pred_additive", "combined_dddg_pred", "epi_pred"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for col in score_cols:
            arrs = np.stack([d[col].to_numpy(dtype=np.float64) for d in dfs], axis=0)
            base[col] = np.nanmean(arrs, axis=0)
            base[f"{col}_seed_sd"] = np.nanstd(arrs, axis=0, ddof=1)
    return base


def _load_megascale_test_frames(msr_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 3-seed ESM-MSR and independent-masked ESM3-small-open on splits_oct06_capped-test."""
    p_dir = msr_root / "final_bench/predictions/splits_oct06_capped-test/final_checkpoints/FINAL_p0"
    msr_dfs = [pd.read_csv(p_dir / f"s{s}/best.ckpt_sigma1.0_unmasked_predictions.csv") for s in (1, 2, 3)]
    msr = msr_dfs[0].copy()
    for col in ["wt_lora_pred", "mt_lora_pred", "combined_pred", "combined_dddg_pred", "epi_pred"]:
        arrs = np.stack([d[col].to_numpy(dtype=np.float64) for d in msr_dfs], axis=0)
        msr[col] = np.nanmean(arrs, axis=0)
    zs_path = msr_root / "esm3_zeroshot_catalog/esm3-small-open-true-zs/independent/megascale/splits_oct06_capped-test.csv"
    zs = pd.read_csv(zs_path)
    return msr, zs


def aggregate_transition_matrix(
    df: pd.DataFrame,
    score_col: str,
    wt_col: str = "wt1",
    mut_col: str = "mut1",
    agg: str = "mean",
) -> pd.DataFrame:
    """Compute a 20x20 WT->MT matrix ordered by BIOCHEM_CATEGORIES with WT==MT masked to NaN."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if score_col not in df.columns:
        raise KeyError(f"Score column {score_col!r} missing.")
    sub = df[[wt_col, mut_col, score_col]].dropna()
    sub = sub[sub[wt_col] != sub[mut_col]]
    grouped = getattr(sub.groupby([wt_col, mut_col])[score_col], agg)().reset_index()
    mat = grouped.pivot(index=wt_col, columns=mut_col, values=score_col)
    mat = mat.reindex(index=ORDERED_AAS, columns=ORDERED_AAS)
    for aa in ORDERED_AAS:
        mat.loc[aa, aa] = np.nan
    return mat


def _circular_aa_layout(gap_fraction: float = 0.04) -> tuple[dict, dict, dict, list[str]]:
    """Compute unit-circle coordinates, angles, and colors for the 20 amino acids."""
    total_aas = 20
    num_clusters = len(BIOCHEM_CATEGORIES)
    total_gap = 2.0 * np.pi * (gap_fraction * num_clusters)
    step = (2.0 * np.pi - total_gap) / total_aas

    positions, angles, colors_map, ordered = {}, {}, {}, []
    theta = 0.0
    for _cat, aas, cmap in BIOCHEM_CATEGORIES:
        shades = cmap(np.linspace(0.42, 0.88, len(aas)))
        for aa, col in zip(aas, shades):
            positions[aa] = (float(np.cos(theta)), float(np.sin(theta)))
            angles[aa] = theta
            colors_map[aa] = col
            ordered.append(aa)
            theta += step
        theta += 2.0 * np.pi * gap_fraction
    return positions, angles, colors_map, ordered


def _bezier_path(p1: tuple[float, float], p2: tuple[float, float], theta1: float, theta2: float, tension: float = 0.5) -> mpath.Path:
    """Create a quadratic Bezier path between two nodes on the unit circle (or a short outer loop)."""
    if p1 == p2:
        ctrl = (p1[0] * 1.42, p1[1] * 1.42)
        verts = [p1, ctrl, p1]
    else:
        dtheta = abs(theta1 - theta2)
        if dtheta > np.pi:
            dtheta = 2.0 * np.pi - dtheta
        vx = np.cos(theta1) + np.cos(theta2)
        vy = np.sin(theta1) + np.sin(theta2)
        r_ctrl = max(0.0, 1.0 - dtheta / np.pi) * tension
        nv = np.hypot(vx, vy)
        ctrl = (0.0, 0.0) if nv < 1e-9 else ((vx / nv) * r_ctrl, (vy / nv) * r_ctrl)
        verts = [p1, ctrl, p2]
    codes = [mpath.Path.MOVETO, mpath.Path.CURVE3, mpath.Path.CURVE3]
    return mpath.Path(verts, codes)


def _draw_x_marks(ax: plt.Axes, arr: np.ndarray, lw: float = 0.85) -> None:
    """Draw crisp 'x' marks on a white cell background for every uncharacterized (NaN) entry."""
    ys, xs = np.where(~np.isfinite(arr))
    for yi, xi in zip(ys, xs):
        ax.plot([xi - 0.40, xi + 0.40], [yi - 0.40, yi + 0.40], color="#666666", lw=lw, zorder=4)
        ax.plot([xi - 0.40, xi + 0.40], [yi + 0.40, yi - 0.40], color="#666666", lw=lw, zorder=4)
        ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1.0, 1.0, fill=False, ec="#d0d0d0", lw=0.45, zorder=3))


def _make_zero_anchored_rdbu(vmin: float, vmax: float, n_pts: int = 257) -> mcolors.LinearSegmentedColormap:
    """Build an RdBu colormap that places white (RdBu(0.5)) at 0.0 under linear Normalize(vmin, vmax)."""
    base = plt.get_cmap("RdBu")
    if not (vmin < 0.0 < vmax):
        cmap = base.copy()
        cmap.set_bad("white")
        return cmap
    z0 = (0.0 - vmin) / (vmax - vmin)
    lo_n = max(2, int(round((n_pts - 1) * z0)))
    hi_n = max(2, (n_pts - 1) - lo_n + 1)
    xs_lo = np.linspace(0.0, z0, lo_n, endpoint=False)
    cols_lo = base(np.linspace(0.0, 0.5, lo_n, endpoint=False))
    xs_hi = np.linspace(z0, 1.0, hi_n)
    cols_hi = base(np.linspace(0.5, 1.0, hi_n))
    stops = [(float(x), tuple(c)) for x, c in zip(np.concatenate([xs_lo, xs_hi]), np.vstack([cols_lo, cols_hi]))]
    cmap = mcolors.LinearSegmentedColormap.from_list("ZeroAnchoredRdBu", stops, N=n_pts)
    cmap.set_bad("white")
    return cmap


def draw_transition_matrix(
    ax: plt.Axes,
    df: pd.DataFrame | None,
    score_col: str | None,
    *,
    mat_override: pd.DataFrame | None = None,
    wt_col: str = "wt1",
    mut_col: str = "mut1",
    norm: mcolors.Normalize | None = None,
    cmap: mcolors.Colormap | None = None,
    show_cbar: bool = True,
    cbar_label: str = r"Mean $\Delta\Delta G$ (kcal/mol)",
    cbar_ticks: list[float] | None = None,
    extend: str = "neither",
    panel_label: str = "",
    panel_title: str = "",
) -> tuple[pd.DataFrame, object]:
    """Draw a 20x20 biochemically grouped WT->MT transition heatmap on `ax`."""
    if mat_override is not None:
        mat = mat_override.reindex(index=ORDERED_AAS, columns=ORDERED_AAS).copy()
        for aa in ORDERED_AAS:
            mat.loc[aa, aa] = np.nan
    else:
        if df is None or score_col is None:
            raise ValueError("Provide either (df, score_col) or mat_override.")
        mat = aggregate_transition_matrix(df, score_col, wt_col=wt_col, mut_col=mut_col, agg="mean")
    vals = mat.to_numpy(dtype=float)

    if norm is None:
        vmin = min(float(np.nanmin(vals)), -0.05)
        vmax = max(float(np.nanmax(vals)), 0.05)
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    if cmap is None:
        cmap = _make_zero_anchored_rdbu(float(norm.vmin), float(norm.vmax))
    else:
        cmap = cmap.copy()
        cmap.set_bad("white")

    im = ax.imshow(vals, cmap=cmap, norm=norm, aspect="equal", interpolation="nearest")
    _draw_x_marks(ax, vals, lw=0.85)
    for b in GROUP_BOUNDS:
        ax.axhline(b - 0.5, color="#111111", lw=1.15, zorder=5)
        ax.axvline(b - 0.5, color="#111111", lw=1.15, zorder=5)

    ax.set_xticks(range(20))
    ax.set_xticklabels(ORDERED_AAS, fontsize=11.5)
    ax.set_yticks(range(20))
    ax.set_yticklabels(ORDERED_AAS, fontsize=11.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Mutant Residue", fontsize=13.5, fontweight="bold", labelpad=7)
    ax.set_ylabel("Wild-Type Residue", fontsize=13.5, fontweight="bold", labelpad=7)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#333333")

    if show_cbar:
        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.044, pad=0.03, extend=extend)
        cbar.set_label(cbar_label, fontsize=12.5, fontweight="bold", labelpad=6)
        if cbar_ticks is not None:
            cbar.set_ticks(cbar_ticks)
            cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
        cbar.ax.tick_params(labelsize=11.2)

    if panel_label:
        ax.text(-0.15, 1.155, panel_label, transform=ax.transAxes, fontsize=18.0, fontweight="bold", va="bottom", ha="left")
    if panel_title:
        ax.text(0.50, 1.155, panel_title, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="bottom", ha="center", color="#222222")
    return mat, im


def aggregate_preference_pairs(
    df: pd.DataFrame,
    score_col: str,
    *,
    use_wt: bool = False,
    seq_dist_threshold: int = 1,
    max_dist: float | None = 8.0,
    normalize: bool = True,
) -> tuple[pd.DataFrame, float, float]:
    """Aggregate unordered amino-acid pairs for circular chord visualization."""
    work = df.copy()
    if "is_double" in work.columns:
        work = work[work["is_double"].astype(bool)]
    elif "mut_type" in work.columns:
        work = work[work["mut_type"].astype(str).str.contains(":")]

    work = work.dropna(subset=[score_col, "wt1", "pos1", "mut1", "wt2", "pos2", "mut2"])
    sdist = (pd.to_numeric(work["pos1"]) - pd.to_numeric(work["pos2"])).abs()
    work = work[sdist > seq_dist_threshold]
    if max_dist is not None and "dist" in work.columns:
        work = work[pd.to_numeric(work["dist"]) <= max_dist]

    if work.empty:
        raise ValueError("No pairs remain after filtering.")

    c1, c2 = ("wt1", "wt2") if use_wt else ("mut1", "mut2")
    work = work.copy()
    work["aa_pair"] = [tuple(sorted((a, b))) for a, b in zip(work[c1], work[c2])]
    counts = work.groupby("aa_pair").size().reset_index(name="pair_count")
    agg = work.groupby("aa_pair")[score_col].mean().reset_index()
    agg = agg.merge(counts, on="aa_pair", how="inner")

    mean_s = float(agg[score_col].mean())
    std_s = float(agg[score_col].std())
    if normalize:
        if std_s <= 0:
            raise ValueError("Cannot normalize zero-variance pair scores.")
        agg["plot_score"] = (agg[score_col] - mean_s) / std_s
    else:
        agg["plot_score"] = agg[score_col]

    return agg, mean_s, std_s


def draw_preference_ring(
    ax: plt.Axes,
    df: pd.DataFrame,
    score_col: str,
    *,
    use_wt: bool = False,
    seq_dist_threshold: int = 1,
    max_dist: float | None = 8.0,
    normalize: bool = False,
    z_clip: float | None = 3.0,
    vmin: float | None = None,
    vmax: float | None = None,
    cbar_ticks: list[float] | None = None,
    cbar_label: str | None = None,
    extend: str = "neither",
    min_lw: float = 0.45,
    max_lw: float = 3.6,
    panel_label: str = "",
    panel_title: str = "",
    unit_label: str = "kcal/mol",
    score_name: str = "Score",
) -> pd.DataFrame:
    """Draw a 20-AA biochemically grouped pairwise chord graph (upgraded Cell 24)."""
    agg, mean_s, std_s = aggregate_preference_pairs(
        df,
        score_col,
        use_wt=use_wt,
        seq_dist_threshold=seq_dist_threshold,
        max_dist=max_dist,
        normalize=normalize,
    )

    if normalize:
        abs_max = max(float(agg["plot_score"].abs().max()), 1e-6)
        if z_clip is not None:
            abs_max = min(abs_max, float(z_clip))
        c_min, c_max = -abs_max, abs_max
    else:
        if vmin is not None and vmax is not None:
            c_min, c_max = float(vmin), float(vmax)
        else:
            abs_max = max(float(agg["plot_score"].abs().max()), 1e-6)
            c_min, c_max = -abs_max, abs_max
    norm = mcolors.Normalize(vmin=c_min, vmax=c_max)

    max_count = int(agg["pair_count"].max())
    min_count = int(agg["pair_count"].min())
    mid_count = int(round(np.sqrt(max(min_count, 1) * max(max_count, 1))))

    def _lw_for_counts(counts: np.ndarray | float) -> np.ndarray | float:
        if max_count <= min_count:
            return 0.5 * (min_lw + max_lw)
        log_lo = np.log(max(float(min_count), 1.0))
        log_hi = np.log(max(float(max_count), 1.0))
        log_n = np.log(np.maximum(counts, 1.0))
        frac = np.clip((log_n - log_lo) / (log_hi - log_lo), 0.0, 1.0)
        return min_lw + frac * (max_lw - min_lw)

    agg["lw"] = _lw_for_counts(agg["pair_count"].to_numpy(dtype=float))
    # Order chords by distance from neutral midpoint so strongest signals draw on top
    c_mid = 0.5 * (c_min + c_max)
    agg["abs_plot"] = (agg["plot_score"] - c_mid).abs()
    agg = agg.sort_values(["abs_plot", "pair_count"], ascending=[True, True]).reset_index(drop=True)

    positions, angles, colors_map, ordered = _circular_aa_layout()
    cmap_edges = plt.get_cmap("RdBu")

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.48, 1.38)

    for _, row in agg.iterrows():
        aa1, aa2 = row["aa_pair"]
        path = _bezier_path(positions[aa1], positions[aa2], angles[aa1], angles[aa2], tension=0.50)
        col = cmap_edges(norm(row["plot_score"]))
        patch = mpatches.PathPatch(
            path,
            fill=False,
            edgecolor=col,
            linewidth=float(row["lw"]),
            alpha=0.72,
            capstyle="round",
            zorder=1,
        )
        ax.add_patch(patch)

    xs = [positions[aa][0] for aa in ordered]
    ys = [positions[aa][1] for aa in ordered]
    cs = [colors_map[aa] for aa in ordered]
    ax.scatter(xs, ys, s=480, c=cs, edgecolor="#111111", linewidth=1.25, zorder=2)
    for aa in ordered:
        x, y = positions[aa]
        ax.text(
            x, y, aa, fontsize=12.0, fontweight="bold", color="white",
            ha="center", va="center", zorder=3,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="#111111")],
        )

    sm = plt.cm.ScalarMappable(cmap=cmap_edges, norm=norm)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, shrink=0.74, extend=extend)
    if cbar_label is None:
        cbar_label = f"Z-Score ({score_name})" if normalize else f"{score_name} ({unit_label})"
    cbar.set_label(cbar_label, fontsize=12.5, fontweight="bold", labelpad=6)
    cbar.ax.tick_params(labelsize=11.0)
    if cbar_ticks is not None:
        cbar.set_ticks(cbar_ticks)
    if normalize:
        cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
        secax = cbar.ax.secondary_yaxis(
            "left", functions=(lambda z: z * std_s + mean_s, lambda r: (r - mean_s) / std_s)
        )
        secax.set_ylabel(f"Raw {score_name} ({unit_label})", fontsize=11.5, labelpad=6)
        secax.tick_params(labelsize=10.5)
        secax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    else:
        cbar.ax.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _pos: "0" if abs(x) < 1e-12 else f"{x:g}")
        )

    # Place count-width legend cleanly at bottom-left, clear of colorbar
    legend_vals = sorted(set([min_count, mid_count, max_count]))
    handles = [
        mlines.Line2D([], [], color="#555555", linewidth=float(_lw_for_counts(float(val))), label=f"n={val:,}")
        for val in legend_vals
    ]
    ax.legend(
        handles=handles,
        title="Pair count (log)",
        loc="lower left",
        bbox_to_anchor=(-0.09, -0.07),
        frameon=False,
        fontsize=10.8,
        title_fontproperties={"weight": "bold", "size": 11.2},
        handlelength=1.8,
        labelspacing=0.30,
    )

    if panel_label:
        ax.text(-0.15, 1.045, panel_label, transform=ax.transAxes, fontsize=18.0, fontweight="bold", va="bottom", ha="left")
    if panel_title:
        ax.text(0.56, 1.045, panel_title, transform=ax.transAxes, fontsize=12.8, fontweight="bold", va="bottom", ha="center", color="#222222")
    return agg


def draw_distance_decay(
    fig: plt.Figure,
    subspec,
    df: pd.DataFrame,
    score_col: str,
    *,
    panel_label: str = "",
    panel_title: str = "",
    y_label: str = r"Epistasis $\delta\Delta\Delta G$ (kcal/mol)",
    y_lim: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Draw log-distance hexbin density of epistasis + marginal distance histogram (upgraded Cell 29)."""
    work = df.dropna(subset=["dist", score_col]).copy()
    work = work[pd.to_numeric(work["dist"]) > 0]
    d = work["dist"].to_numpy(dtype=float)
    y = work[score_col].to_numpy(dtype=float)

    gs = GridSpecFromSubplotSpec(
        2, 2, subplot_spec=subspec, width_ratios=[1.0, 0.036], height_ratios=[3.0, 1.05],
        wspace=0.05, hspace=0.08,
    )
    ax_sc = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[1, 0], sharex=ax_sc)
    cax = fig.add_subplot(gs[0, 1])

    hb = ax_sc.hexbin(d, y, gridsize=(68, 46), cmap=PINK_PURPLE_CMAP, mincnt=1, bins="log", xscale="log")
    ax_sc.axhline(0.0, color="#222222", linestyle="--", lw=0.9, alpha=0.55)
    ax_sc.axvline(8.0, color="#1b7837", linestyle=":", lw=1.0, alpha=0.65)

    # Binned median & 10th/90th percentile envelope on log-spaced distance bins
    d_min, d_max = float(d.min()), float(d.max())
    edges = np.logspace(np.log10(d_min), np.log10(d_max), 22)
    centers, meds, p10s, p90s = [], [], [], []
    for k in range(len(edges) - 1):
        mask = (d >= edges[k]) & (d < edges[k + 1] if k < len(edges) - 2 else d <= edges[k + 1])
        if mask.sum() >= 25:
            centers.append(np.sqrt(edges[k] * edges[k + 1]))
            meds.append(np.median(y[mask]))
            p10s.append(np.quantile(y[mask], 0.10))
            p90s.append(np.quantile(y[mask], 0.90))
    if centers:
        ax_sc.plot(centers, meds, color="#111111", lw=1.4, label="Median")
        ax_sc.plot(centers, p90s, color="#111111", lw=1.0, ls="--", alpha=0.75, label="10th/90th pct.")
        ax_sc.plot(centers, p10s, color="#111111", lw=1.0, ls="--", alpha=0.75)

    if y_lim is not None:
        ax_sc.set_ylim(y_lim)
    ax_sc.set_ylabel(y_label, fontsize=13.5, fontweight="bold")
    ax_sc.tick_params(axis="x", which="both", labelbottom=False)
    ax_sc.tick_params(axis="y", labelsize=11.5)

    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("Count (log)", fontsize=12.5, fontweight="bold")
    cb.ax.tick_params(labelsize=11.0)

    hist_bins = np.logspace(np.log10(d_min), np.log10(d_max), 45)
    ax_hist.hist(d, bins=hist_bins, color="#8e24aa", edgecolor="white", linewidth=0.4)
    ax_hist.axvline(8.0, color="#1b7837", linestyle=":", lw=1.0, alpha=0.65)
    ax_hist.set_xscale("log")
    ax_hist.set_ylabel("Count", fontsize=12.5, fontweight="bold")
    ax_hist.set_xlabel("Closest heavy-atom distance (Å, log scale)", fontsize=13.5, fontweight="bold", labelpad=5)
    ax_hist.grid(axis="y", linestyle=":", alpha=0.5)
    ax_hist.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
    ax_hist.tick_params(axis="y", labelsize=11.0)

    cand_ticks = [3, 4, 5, 6, 8, 10, 15, 20, 30, 40]
    ticks = [t for t in cand_ticks if d_min * 0.9 <= t <= d_max * 1.05]
    ax_hist.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax_hist.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax_hist.xaxis.set_minor_locator(ticker.NullLocator())
    ax_hist.tick_params(axis="x", labelsize=11.5)

    rho_abs, _ = spearmanr(d, np.abs(y))
    m_lt6 = float(np.mean(np.abs(y[d <= 6.0]))) if (d <= 6.0).any() else np.nan
    m_gt15 = float(np.mean(np.abs(y[d > 15.0]))) if (d > 15.0).any() else np.nan
    stat_str = (
        f"n = {len(d):,}\n"
        f"ρ(|δΔΔG|, d) = {rho_abs:+.3f}\n"
        f"E[|δΔΔG|] ≤6Å: {m_lt6:.3f}\n"
        f"E[|δΔΔG|] >15Å: {m_gt15:.3f}"
    )
    ax_sc.text(
        0.97, 0.96, stat_str, transform=ax_sc.transAxes,
        fontsize=11.2, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.88),
    )
    if centers:
        ax_sc.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85, fontsize=11.2)

    if panel_label:
        ax_sc.text(-0.15, 1.045, panel_label, transform=ax_sc.transAxes, fontsize=18.5, fontweight="bold", va="bottom", ha="left")
    if panel_title:
        ax_sc.text(0.50, 1.045, panel_title, transform=ax_sc.transAxes, fontsize=13.8, fontweight="bold", va="bottom", ha="center", color="#222222")

    return {"n": float(len(d)), "rho_abs_dist": float(rho_abs), "mean_abs_le6": m_lt6, "mean_abs_gt15": m_gt15}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        tmp = p.with_name(f"{stem}.{ext}.tmp")
        fig.savefig(tmp, format=ext, dpi=220, bbox_inches="tight")
        os.replace(tmp, p)
    plt.close(fig)


def _load_residue_heavy_coords(pdb_path: Path) -> list[np.ndarray]:
    """Load per-residue heavy-atom coordinates from chain 0 of a PDB."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_path.stem, str(pdb_path))
    chain = next(next(struct.get_models()).get_chains())
    coords = []
    for r in chain.get_residues():
        if r.id[0] != " ":
            continue
        atoms = [a.coord for a in r.get_atoms() if (a.element or "").strip().upper() != "H"]
        coords.append(np.asarray(atoms, dtype=np.float32))
    return coords


def _per_domain_smooth_residuals(
    x: np.ndarray,
    y: np.ndarray,
    domains: np.ndarray | None = None,
) -> np.ndarray:
    """Compute adaptive per-domain floor-corrected residuals (<=15 quantile bins, >=25 doubles/bin)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    out = np.full(len(y_arr), np.nan, dtype=float)
    if domains is None:
        ok = np.isfinite(x_arr) & np.isfinite(y_arr)
        n_ok = int(ok.sum())
        if n_ok >= 3:
            nb = EPI.per_domain_smooth_nbins(n_ok)
            out[ok] = y_arr[ok] - E.smooth_on(x_arr[ok], y_arr[ok], nbins=nb)
        return out
    dom_arr = np.asarray(domains, dtype=str)
    for dom in np.unique(dom_arr):
        sel = (dom_arr == dom) & np.isfinite(x_arr) & np.isfinite(y_arr)
        n_d = int(sel.sum())
        if n_d >= 3:
            nb = EPI.per_domain_smooth_nbins(n_d)
            out[sel] = y_arr[sel] - E.smooth_on(x_arr[sel], y_arr[sel], nbins=nb)
    return out


def _load_or_build_megascale_train_test_doubles(screen_dir: Path, repo_root: Path) -> pd.DataFrame:
    """Load or build cached MegaScale train vs. test double mutants with 3D pair distances & per-domain sat.-corr. dddG."""
    cache_path = screen_dir / "megascale_train_test_doubles_dist.csv.gz"
    if cache_path.is_file():
        cached = pd.read_csv(cache_path)
        for sp_name in ("train", "test"):
            m_sp = cached["split"] == sp_name
            if m_sp.any():
                cached.loc[m_sp, "dddG_satcorr"] = _per_domain_smooth_residuals(
                    cached.loc[m_sp, "x_add"].to_numpy(float),
                    cached.loc[m_sp, "dddG"].to_numpy(float),
                    cached.loc[m_sp, "WT_name"].astype(str).to_numpy(),
                )
        return cached

    raw_csv = Path(
        os.environ.get("MSR_TSUBOYAMA_CSV", DATA_DIR / "tsuboyama" / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv")
    ).expanduser()
    pdb_root = TSUBOYAMA_PDB_DIR
    split_pkl = repo_root / "data/splits_oct06_capped.pkl"
    with open(split_pkl, "rb") as f:
        splits = pickle.load(f)
    train_set = set(splits["train"])
    test_set = set(splits["test"])
    keep_wt = train_set | test_set

    raw = pd.read_csv(raw_csv, usecols=["WT_name", "mut_type", "ddG_ML", "dG_ML"], low_memory=False)
    raw = raw[raw["WT_name"].isin(keep_wt)].copy()
    raw["split"] = np.where(raw["WT_name"].isin(train_set), "train", "test")

    frames = []
    for sp_name in ("train", "test"):
        sub = raw[raw["split"] == sp_name].copy()
        sub["ddG_num"] = pd.to_numeric(sub["ddG_ML"], errors="coerce")
        sub["dG_num"] = pd.to_numeric(sub["dG_ML"], errors="coerce")
        mut_s = sub["mut_type"].astype(str)
        is_s = (~mut_s.str.contains(":")) & (mut_s != "wt") & (~mut_s.str.contains("ins|del"))
        dg_wt_map = (
            (sub.loc[is_s, "dG_num"] - sub.loc[is_s, "ddG_num"])
            .groupby(sub.loc[is_s, "WT_name"])
            .median()
            .to_dict()
        )
        s_map = sub.loc[is_s & sub["ddG_num"].notna()].groupby(["WT_name", "mut_type"])["ddG_num"].mean().to_dict()

        is_d = mut_s.str.contains(":") & (~mut_s.str.contains("ins|del"))
        dbl = sub[is_d & sub["ddG_num"].notna()].copy()
        parts = dbl["mut_type"].str.split(":")
        dbl = dbl[parts.str.len() == 2].copy()
        m1 = dbl["mut_type"].str.split(":").str[0]
        m2 = dbl["mut_type"].str.split(":").str[1]
        dbl["ddG_A"] = [s_map.get((w, a), np.nan) for w, a in zip(dbl["WT_name"], m1)]
        dbl["ddG_B"] = [s_map.get((w, b), np.nan) for w, b in zip(dbl["WT_name"], m2)]
        dbl["dG_wt"] = dbl["WT_name"].map(dg_wt_map)
        dbl = dbl.dropna(subset=["ddG_A", "ddG_B", "dG_wt"]).copy()
        dbl["dddG"] = dbl["ddG_num"] - dbl["ddG_A"] - dbl["ddG_B"]
        dbl["x_add"] = dbl["dG_wt"] + dbl["ddG_A"] + dbl["ddG_B"]
        dbl["dddG_satcorr"] = _per_domain_smooth_residuals(
            dbl["x_add"].to_numpy(float),
            dbl["dddG"].to_numpy(float),
            dbl["WT_name"].astype(str).to_numpy(),
        )
        p1 = dbl["mut_type"].str.split(":").str[0].str[1:-1].astype(int)
        p2 = dbl["mut_type"].str.split(":").str[1].str[1:-1].astype(int)
        dbl["p1"] = np.minimum(p1, p2)
        dbl["p2"] = np.maximum(p1, p2)

        uniq_pairs = dbl[["WT_name", "p1", "p2"]].drop_duplicates()
        pair_dist: dict[tuple[str, int, int], float] = {}
        for wt_name, grp in uniq_pairs.groupby("WT_name"):
            cand = pdb_root / wt_name
            if not cand.is_file():
                cand = pdb_root / wt_name.replace("|", ":")
            if not cand.is_file():
                continue
            coords = _load_residue_heavy_coords(cand)
            for a, b in zip(grp["p1"], grp["p2"]):
                if 1 <= a <= len(coords) and 1 <= b <= len(coords):
                    pair_dist[(wt_name, int(a), int(b))] = float(cdist(coords[a - 1], coords[b - 1]).min())
        dbl["dist"] = [
            pair_dist.get((w, int(a), int(b)), np.nan)
            for w, a, b in zip(dbl["WT_name"], dbl["p1"], dbl["p2"])
        ]
        dbl = dbl.dropna(subset=["dist"]).copy()
        frames.append(dbl[["split", "WT_name", "mut_type", "p1", "p2", "dist", "dG_wt", "x_add", "dddG", "dddG_satcorr"]])

    out_df = pd.concat(frames, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".gz.tmp")
    out_df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, cache_path)
    return out_df


def draw_megascale_train_test_distributions(df_tt: pd.DataFrame) -> tuple[plt.Figure, dict[str, float]]:
    """Build 2x2 figure comparing MegaScale train vs. test pair distances and saturation-corrected epistasis."""
    train_col, test_col = "#3b6ea5", "#d95f02"
    df_tr = df_tt[df_tt["split"] == "train"].copy()
    df_te = df_tt[df_tt["split"] == "test"].copy()
    pairs_tr = df_tr.groupby(["WT_name", "p1", "p2"])["dist"].first()
    pairs_te = df_te.groupby(["WT_name", "p1", "p2"])["dist"].first()

    fig = plt.figure(figsize=(14.4, 10.8), facecolor="white")
    outer = GridSpec(2, 2, figure=fig, left=0.075, right=0.945, top=0.925, bottom=0.075, wspace=0.32, hspace=0.36)

    # a. Unique position-pair closest heavy-atom distance distribution
    ax_a = fig.add_subplot(outer[0, 0])
    dist_bins = np.arange(1.0, 16.5, 0.5)
    for label, vals, col in [
        (f"Train ({len(pairs_tr)} pairs, {df_tr['WT_name'].nunique()} domains)", pairs_tr.to_numpy(float), train_col),
        (f"Test ({len(pairs_te)} pairs, {df_te['WT_name'].nunique()} domains)", pairs_te.to_numpy(float), test_col),
    ]:
        w = np.full(len(vals), 100.0 / max(len(vals), 1))
        ax_a.hist(vals, bins=dist_bins, weights=w, histtype="stepfilled", color=col, alpha=0.30, edgecolor="none")
        ax_a.hist(vals, bins=dist_bins, weights=w, histtype="step", color=col, lw=1.6, label=label)
    ax_a.axvline(8.0, color="#1b7837", linestyle=":", lw=1.2)
    ax_a.set_xlim(1.0, 16.5)
    ax_a.set_xlabel("Closest heavy-atom distance (Å)", fontsize=13.2, fontweight="bold")
    ax_a.set_ylabel("Unique position pairs (%)", fontsize=13.2, fontweight="bold")
    ax_a.tick_params(labelsize=11.5)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=11.0)
    stat_a = (
        f"Train med: {pairs_tr.median():.2f} Å (max {pairs_tr.max():.1f}, >8Å: {(pairs_tr > 8.0).sum()})\n"
        f"Test med:  {pairs_te.median():.2f} Å (max {pairs_te.max():.1f}, >8Å: {(pairs_te > 8.0).sum()})"
    )
    ax_a.text(
        0.97, 0.67, stat_a, transform=ax_a.transAxes, fontsize=10.8, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax_a.text(-0.15, 1.05, "a", transform=ax_a.transAxes, fontsize=18.0, fontweight="bold", va="bottom", ha="left")
    ax_a.text(0.50, 1.05, "Unique position-pair distance (Train vs. Test)", transform=ax_a.transAxes, fontsize=13.5, fontweight="bold", va="bottom", ha="center", color="#222222")

    # b. Saturation-corrected (solid) vs raw (dashed) epistasis density
    ax_b = fig.add_subplot(outer[0, 1])
    epi_bins = np.linspace(-2.4, 3.2, 65)
    for label_sc, label_raw, sub_df, col in [
        (f"Train sat.-corr. (n={len(df_tr):,})", "Train raw δΔΔG", df_tr, train_col),
        (f"Test sat.-corr. (n={len(df_te):,})", "Test raw δΔΔG", df_te, test_col),
    ]:
        sc_vals = sub_df["dddG_satcorr"].to_numpy(float)
        rw_vals = sub_df["dddG"].to_numpy(float)
        ax_b.hist(sc_vals, bins=epi_bins, density=True, histtype="stepfilled", color=col, alpha=0.28, edgecolor="none")
        ax_b.hist(sc_vals, bins=epi_bins, density=True, histtype="step", color=col, lw=1.6, label=label_sc)
        ax_b.hist(rw_vals, bins=epi_bins, density=True, histtype="step", color=col, lw=1.1, ls="--", alpha=0.80, label=label_raw)
    ax_b.axvline(0.0, color="#222222", linestyle="--", lw=0.9, alpha=0.6)
    ax_b.set_xlim(-2.4, 3.2)
    ax_b.set_ylim(0.0, max(ax_b.get_ylim()[1] * 1.22, 0.98))
    ax_b.set_xlabel(r"Experimental $\delta\Delta\Delta G$ (kcal/mol)", fontsize=13.2, fontweight="bold")
    ax_b.set_ylabel("Density", fontsize=13.2, fontweight="bold")
    ax_b.tick_params(labelsize=11.5)
    ax_b.grid(axis="y", linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=10.2, handlelength=1.5, borderpad=0.35)
    stat_b = (
        f"Train / Test:\n"
        f"Sat.-corr. SD: {df_tr['dddG_satcorr'].std():.3f} / {df_te['dddG_satcorr'].std():.3f}\n"
        f"E[|sat.-corr.|]: {np.abs(df_tr['dddG_satcorr']).mean():.3f} / {np.abs(df_te['dddG_satcorr']).mean():.3f}\n"
        f"Raw bias: {df_tr['dddG'].mean():+.3f} / {df_te['dddG'].mean():+.3f}"
    )
    ax_b.text(
        0.97, 0.96, stat_b, transform=ax_b.transAxes, fontsize=10.2, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax_b.text(-0.15, 1.05, "b", transform=ax_b.transAxes, fontsize=18.0, fontweight="bold", va="bottom", ha="left")
    ax_b.text(0.50, 1.05, "Saturation-corrected vs. raw epistasis", transform=ax_b.transAxes, fontsize=13.5, fontweight="bold", va="bottom", ha="center", color="#222222")

    # c & d. Train and Test saturation-corrected epistasis vs distance
    stats_out: dict[str, float] = {
        "n_train": float(len(df_tr)),
        "n_test": float(len(df_te)),
        "n_pairs_train": float(len(pairs_tr)),
        "n_pairs_test": float(len(pairs_te)),
        "dist_med_train": float(pairs_tr.median()),
        "dist_med_test": float(pairs_te.median()),
        "dist_max_train": float(pairs_tr.max()),
        "dist_max_test": float(pairs_te.max()),
        "n_pairs_gt8_train": float((pairs_tr > 8.0).sum()),
        "n_pairs_gt8_test": float((pairs_te > 8.0).sum()),
    }

    for idx_panel, (sp_label, sub_df, pairs_s, p_letter, p_title) in enumerate([
        ("train", df_tr, pairs_tr, "c", "MegaScale Train · Sat.-corr. epistasis vs. distance"),
        ("test", df_te, pairs_te, "d", "MegaScale Test · Sat.-corr. epistasis vs. distance"),
    ]):
        sub_gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, idx_panel], width_ratios=[1.0, 0.040], wspace=0.05)
        ax_h = fig.add_subplot(sub_gs[0, 0])
        cax_h = fig.add_subplot(sub_gs[0, 1])

        d_arr = sub_df["dist"].to_numpy(float)
        y_arr = sub_df["dddG_satcorr"].to_numpy(float)

        if sp_label == "test" and float(pairs_s.max()) < 8.0:
            ax_h.axvspan(float(pairs_s.max()) + 0.1, 16.5, color="#f3f3f3", alpha=0.9, zorder=0)
            ax_h.text(
                11.8, -1.6, f"No measured test pairs\n> {pairs_s.max():.1f} Å",
                ha="center", va="center", fontsize=12.0, color="#555555", style="italic",
            )

        hb = ax_h.hexbin(
            d_arr, y_arr, gridsize=(52, 40), extent=(1.0, 16.5, -2.5, 2.5),
            cmap=PINK_PURPLE_CMAP, mincnt=1, bins="log",
        )
        ax_h.axhline(0.0, color="#222222", linestyle="--", lw=0.9, alpha=0.6)
        ax_h.axvline(8.0, color="#1b7837", linestyle=":", lw=1.1, alpha=0.75)

        ax_h.set_xlim(1.0, 16.5)
        ax_h.set_ylim(-2.5, 2.5)
        ax_h.set_xlabel("Closest heavy-atom distance (Å)", fontsize=13.2, fontweight="bold")
        ax_h.set_ylabel(r"Sat.-corr. $\delta\Delta\Delta G$ (kcal/mol)", fontsize=13.2, fontweight="bold")
        ax_h.tick_params(labelsize=11.5)

        cb = fig.colorbar(hb, cax=cax_h)
        cb.set_label("Count (log)", fontsize=12.5, fontweight="bold")
        cb.ax.tick_params(labelsize=11.0)

        rho_abs, _ = spearmanr(d_arr, np.abs(y_arr))
        m_le4 = float(np.mean(np.abs(y_arr[d_arr <= 4.0]))) if (d_arr <= 4.0).any() else np.nan
        m_gt8 = float(np.mean(np.abs(y_arr[d_arr > 8.0]))) if (d_arr > 8.0).any() else np.nan
        stats_out[f"rho_abs_{sp_label}"] = float(rho_abs)
        stats_out[f"mean_abs_le4_{sp_label}"] = m_le4
        stats_out[f"mean_abs_gt8_{sp_label}"] = m_gt8

        stat_line_extra = f"E[|r|] >8Å: {m_gt8:.3f}" if np.isfinite(m_gt8) else f"max d: {pairs_s.max():.2f} Å"
        stat_str = (
            f"n = {len(d_arr):,} ({len(pairs_s)} pairs)\n"
            f"ρ(|r|, d) = {rho_abs:+.3f}\n"
            f"E[|r|] ≤4Å: {m_le4:.3f}\n"
            f"{stat_line_extra}"
        )
        ax_h.text(
            0.97, 0.96, stat_str, transform=ax_h.transAxes, fontsize=11.0, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )
        ax_h.text(-0.16, 1.05, p_letter, transform=ax_h.transAxes, fontsize=18.0, fontweight="bold", va="bottom", ha="left")
        ax_h.text(0.54, 1.05, p_title, transform=ax_h.transAxes, fontsize=13.2, fontweight="bold", va="bottom", ha="center", color="#222222")

    return fig, stats_out


def build_all(screen_dir: Path, msr_root: Path, out_dir: Path) -> None:
    style.setup()
    ann_dir = out_dir / "annotations"
    src_dir = out_dir / "source_data"
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    df_2d1u_msr = _load_seeded_screen(screen_dir, "2d1u")
    df_2d1u_zs = _read_screen_table(screen_dir, "2d1u_esm3_zs")
    df_t33_msr = _load_seeded_screen(screen_dir, "test33_ala")
    df_t33_zs = _read_screen_table(screen_dir, "test33_ala_esm3_zs")
    df_mega_msr, df_mega_zs = _load_megascale_test_frames(msr_root)

    fr_mega = msr_data.load_frame("tsuboyama_capped_test")
    dg_wt_by_code = fr_mega.spine.groupby("code")["dG_wt"].first().to_dict()
    df_mega_msr["dG_wt"] = df_mega_msr["code"].map(dg_wt_by_code)

    summary_rows: list[dict] = []

    # ------------------------------------------------------------------
    # Figure 1: Single-mutation WT->MT biochemical preferences (2x2)
    # ------------------------------------------------------------------
    # Exclude floor-/range-censored variants (cens != 0) per canonical analysis convention
    s_2d1u_msr = df_2d1u_msr[~df_2d1u_msr["is_double"]].copy()
    s_mega_msr = df_mega_msr[(~df_mega_msr["mut_type"].str.contains(":")) & (df_mega_msr["cens"] == 0)].copy()
    s_mega_msr["pred_tobit"] = tobit.linked(
        s_mega_msr["combined_pred"].to_numpy(dtype=float),
        s_mega_msr["dG_wt"].to_numpy(dtype=float),
    )
    unc_single_keys = set(zip(s_mega_msr["code"], s_mega_msr["mut_type"]))
    s_mega_zs = df_mega_zs[~df_mega_zs["mut_type"].str.contains(":")].copy()
    if "cens" in s_mega_zs.columns:
        s_mega_zs = s_mega_zs[s_mega_zs["cens"] == 0].copy()
    else:
        s_mega_zs = s_mega_zs[
            [(c, m) in unc_single_keys for c, m in zip(s_mega_zs["code"], s_mega_zs["mut_type"])]
        ].copy()
    s_2d1u_exp = s_mega_msr[(s_mega_msr["code"] == "2D1U") & s_mega_msr["ddG_ML"].notna()].copy()

    m_2d1u = aggregate_transition_matrix(s_2d1u_msr, "combined_pred")
    m_mega_lat = aggregate_transition_matrix(s_mega_msr, "combined_pred")
    m_mega_tob = aggregate_transition_matrix(s_mega_msr, "pred_tobit")
    m_exp = aggregate_transition_matrix(s_mega_msr, "ddG_ML")
    m_delta = m_mega_tob - m_exp
    m_zs = aggregate_transition_matrix(s_mega_zs, "wt_lora_pred")
    m_2d1u_exp_pred = aggregate_transition_matrix(s_2d1u_exp, "combined_pred")
    m_2d1u_exp_gt = aggregate_transition_matrix(s_2d1u_exp, "ddG_ML")

    mask_valid = np.isfinite(m_exp.values) & np.isfinite(m_mega_lat.values)
    mask_2d1u = mask_valid & np.isfinite(m_2d1u.values)
    mask_2d1u_exp = np.isfinite(m_2d1u_exp_gt.values) & np.isfinite(m_2d1u_exp_pred.values)
    r_msr_exp, _ = pearsonr(m_exp.values[mask_valid], m_mega_lat.values[mask_valid])
    rho_msr_exp, _ = spearmanr(m_exp.values[mask_valid], m_mega_lat.values[mask_valid])
    r_tob_exp, _ = pearsonr(m_exp.values[mask_valid], m_mega_tob.values[mask_valid])
    rho_tob_exp, _ = spearmanr(m_exp.values[mask_valid], m_mega_tob.values[mask_valid])
    delta_sd = float(np.nanstd(m_delta.values[mask_valid]))
    delta_mean = float(np.nanmean(m_delta.values[mask_valid]))
    r_zs_exp, _ = pearsonr(m_exp.values[mask_valid], m_zs.values[mask_valid])
    rho_zs_exp, _ = spearmanr(m_exp.values[mask_valid], m_zs.values[mask_valid])
    rho_2d1u_mega, _ = spearmanr(m_2d1u.values[mask_2d1u], m_mega_lat.values[mask_2d1u])
    r_2d1u_exp, _ = pearsonr(m_2d1u_exp_gt.values[mask_2d1u_exp], m_2d1u_exp_pred.values[mask_2d1u_exp])
    rho_2d1u_exp, _ = spearmanr(m_2d1u_exp_gt.values[mask_2d1u_exp], m_2d1u_exp_pred.values[mask_2d1u_exp])

    shared_norm_s = mcolors.Normalize(vmin=-3.0, vmax=1.0)
    shared_cmap_s = _make_zero_anchored_rdbu(-3.0, 1.0)
    shared_ticks_s = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
    delta_norm_s = mcolors.Normalize(vmin=-0.6, vmax=0.6)
    delta_cmap_s = plt.get_cmap("RdBu")
    delta_ticks_s = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]

    fig1, axes1 = plt.subplots(2, 2, figsize=(14.4, 13.0), facecolor="white")
    draw_transition_matrix(
        axes1[0, 0], s_mega_msr, "ddG_ML", norm=shared_norm_s, cmap=shared_cmap_s,
        cbar_ticks=shared_ticks_s, extend="both", cbar_label=r"Mean $\Delta\Delta G$ (kcal/mol)",
        panel_label="a", panel_title="MegaScale test · Experimental",
    )
    draw_transition_matrix(
        axes1[0, 1], s_mega_msr, "combined_pred", norm=shared_norm_s, cmap=shared_cmap_s,
        cbar_ticks=shared_ticks_s, extend="both", cbar_label=r"Mean $\Delta\Delta G$ (kcal/mol)",
        panel_label="b", panel_title="MegaScale test · ESM-MSR (latent)",
    )
    draw_transition_matrix(
        axes1[1, 0], None, None, mat_override=m_delta, norm=delta_norm_s, cmap=delta_cmap_s,
        cbar_ticks=delta_ticks_s, extend="both", cbar_label=r"$\Delta$ Mean $\Delta\Delta G$ (kcal/mol)",
        panel_label="c", panel_title="MegaScale test · Δ (Tobit − Experimental)",
    )
    draw_transition_matrix(
        axes1[1, 1], s_2d1u_msr, "combined_pred", norm=shared_norm_s, cmap=shared_cmap_s,
        cbar_ticks=shared_ticks_s, extend="both", cbar_label=r"Mean $\Delta\Delta G$ (kcal/mol)",
        panel_label="d", panel_title="2D1U · ESM-MSR (latent)",
    )
    fig1.subplots_adjust(left=0.07, right=0.95, top=0.89, bottom=0.04, wspace=0.33, hspace=0.34)
    _save_fig(fig1, out_dir, "_biochem_case_study_2d1u_singles")

    ann1 = f"""Supplementary Figure — Single-Mutation Biochemical Preferences on the MegaScale Test Set and 2D1U
========================================================================================================

Case study of wild-type-to-mutant (WT->MT) single-substitution stability preferences across the 20 canonical
amino acids grouped into five biochemical classes (Hydrophobic: A, V, L, I, M, F, W, P, G; Polar: S, T, Y, N, Q;
Positive: R, H, K; Negative: D, E; Special: C). Panels a, b, and d share a linear kcal/mol scale [-3.0, +1.0]
with white anchored strictly at 0.0 kcal/mol; panel c uses a symmetric linear residual scale [-0.6, +0.6] kcal/mol.
Crossed-out cells ('x' on white) mark unobserved substitutions or synonymous diagonal entries (WT = MT).

  - a. 20x20 grouped WT->MT mean experimental ddG_ML matrix across all 37 MegaScale test libraries
       (n = {len(s_mega_msr):,} uncensored single mutants; censored variants excluded).
  - b. 20x20 grouped WT->MT mean latent ddG matrix on the same 37 MegaScale test libraries predicted by
       3-seed ESM-MSR (cell-level correlation vs. experimental matrix a: Pearson r = {r_msr_exp:.3f},
       Spearman rho = {rho_msr_exp:.3f}; cf. ESM3-small-open true zero-shot r = {r_zs_exp:.3f}, rho = {rho_zs_exp:.3f}).
  - c. Cell-level difference matrix (Tobit-linked ESM-MSR minus Experimental ddG_ML, using
       tobit_link(sigma_y=0.28, mu_f=-0.14, sigma_f=0.50); Tobit-linked vs. experimental cell r = {r_tob_exp:.3f},
       rho = {rho_tob_exp:.3f}): cell-level mean = {delta_mean:+.3f} kcal/mol, SD = {delta_sd:.3f} kcal/mol.
       After accounting for the unfolding floor via the Tobit link, systematic bias collapses across all substitutions
       (including Proline); the only remaining |Delta| > 0.4 cells lie along the WT Cys row, where the 37-domain test
       set contains only a single WT Cys residue (2WNM pos 53, n = 1/cell).
  - d. 20x20 grouped WT->MT mean latent ddG matrix for held-out test domain 2D1U (E. coli FecA signaling
       domain, 72 aa; n = {len(s_2d1u_msr):,} single mutants) predicted by 3-seed ESM-MSR (cell-level Spearman vs.
       MegaScale ESM-MSR matrix: rho = {rho_2d1u_mega:.3f}; against measured 2D1U uncensored experimental singles n = {len(s_2d1u_exp):,}:
       cell r = {r_2d1u_exp:.3f}, rho = {rho_2d1u_exp:.3f}).
"""
    atomic_write_text(ann_dir / "_biochem_case_study_2d1u_singles.txt", ann1)

    # ------------------------------------------------------------------
    # Prepare beyond-global / saturation-corrected double tables
    # ------------------------------------------------------------------
    # Canonical uncensored doubles (cens == 0) whose constituent singles are also uncensored (n = 12,455;
    # exact 1:1 match to Main Figure 2 / epi_metrics.py). Condition ESM-MSR beyond-global residuals strictly
    # on latent wt_lora_pred (L_A + L_B, never experimental dG_wt) per Rule #13.
    s_mega_map = {
        (r.code, r.mut_type): float(r.ddG_ML)
        for r in s_mega_msr[s_mega_msr["ddG_ML"].notna()].itertuples()
    }
    d_mega_exp = df_mega_msr[
        df_mega_msr["mut_type"].str.contains(":")
        & (df_mega_msr["cens"] == 0)
        & df_mega_msr["dddG_ML"].notna()
    ].copy()
    yA = np.array([s_mega_map.get((c, m.split(":")[0]), np.nan) for c, m in zip(d_mega_exp["code"], d_mega_exp["mut_type"])], dtype=float)
    yB = np.array([s_mega_map.get((c, m.split(":")[1]), np.nan) for c, m in zip(d_mega_exp["code"], d_mega_exp["mut_type"])], dtype=float)
    valid_d = np.isfinite(yA) & np.isfinite(yB)
    d_mega_exp = d_mega_exp[valid_d].copy()
    yA = yA[valid_d]
    yB = yB[valid_d]
    x_exp = d_mega_exp["dG_wt"].to_numpy(dtype=float) + yA + yB
    d_mega_exp["dddG_satcorr"] = _per_domain_smooth_residuals(
        x_exp,
        d_mega_exp["dddG_ML"].to_numpy(dtype=float),
        d_mega_exp["code"].astype(str).to_numpy(),
    )
    d_mega_exp["msr_beyond"] = _per_domain_smooth_residuals(
        d_mega_exp["wt_lora_pred"].to_numpy(dtype=float),
        d_mega_exp["combined_dddg_pred"].to_numpy(dtype=float),
        d_mega_exp["code"].astype(str).to_numpy(),
    )

    d_2d1u_msr = df_2d1u_msr[df_2d1u_msr["is_double"] & (df_2d1u_msr["dist"] <= 8.0)].copy()
    d_2d1u_msr["beyond"] = _per_domain_smooth_residuals(
        d_2d1u_msr["wt_lora_pred"].to_numpy(dtype=float),
        d_2d1u_msr["combined_dddg_pred"].to_numpy(dtype=float),
        domains=None,
    )
    d_2d1u_zs = df_2d1u_zs[df_2d1u_zs["is_double"] & (df_2d1u_zs["dist"] <= 8.0)].copy()
    d_2d1u_zs["beyond"] = _per_domain_smooth_residuals(
        d_2d1u_zs["wt_lora_pred"].to_numpy(dtype=float),
        d_2d1u_zs["combined_dddg_pred"].to_numpy(dtype=float),
        domains=None,
    )
    d_2d1u_ala = d_2d1u_msr[d_2d1u_msr["is_ala_cycle"]].copy()
    d_2d1u_zs_ala = d_2d1u_zs[d_2d1u_zs["is_ala_cycle"]].copy()

    d_t33_msr_c = df_t33_msr[df_t33_msr["is_double"] & (df_t33_msr["dist"] <= 8.0)].copy()
    d_t33_msr_c["beyond"] = _per_domain_smooth_residuals(
        d_t33_msr_c["wt_lora_pred"].to_numpy(dtype=float),
        d_t33_msr_c["combined_dddg_pred"].to_numpy(dtype=float),
        d_t33_msr_c["code"].astype(str).to_numpy(),
    )
    d_t33_zs_c = df_t33_zs[df_t33_zs["is_double"] & (df_t33_zs["dist"] <= 8.0)].copy()
    d_t33_zs_c["beyond"] = _per_domain_smooth_residuals(
        d_t33_zs_c["wt_lora_pred"].to_numpy(dtype=float),
        d_t33_zs_c["combined_dddg_pred"].to_numpy(dtype=float),
        d_t33_zs_c["code"].astype(str).to_numpy(),
    )

    d_2d1u_msr_all = df_2d1u_msr[df_2d1u_msr["is_double"]].copy()
    d_2d1u_zs_all = df_2d1u_zs[df_2d1u_zs["is_double"]].copy()

    # ------------------------------------------------------------------
    # Figure 2A: 2D1U Epistasis Rings (2x2: Top=WT Ala/Gly, Bottom=MT)
    # ------------------------------------------------------------------
    fig2a, axes2a = plt.subplots(2, 2, figsize=(12.8, 11.4), facecolor="white")
    agg_2a = draw_preference_ring(
        axes2a[0, 0], d_2d1u_ala, "beyond",
        use_wt=True, max_dist=8.0, normalize=False,
        vmin=-0.25, vmax=0.25, cbar_ticks=[-0.25, -0.125, 0.0, 0.125, 0.25], extend="both",
        cbar_label="Latent δΔΔG residual (kcal/mol)",
        panel_label="a", panel_title="2D1U · ESM-MSR (WT Ala/Gly)",
    )
    agg_2b = draw_preference_ring(
        axes2a[0, 1], d_2d1u_zs_ala, "beyond",
        use_wt=True, max_dist=8.0, normalize=False,
        vmin=-1.2, vmax=1.2, cbar_ticks=[-1.2, -0.6, 0.0, 0.6, 1.2], extend="both",
        cbar_label="δΔΔG residual (log-odds)",
        panel_label="b", panel_title="2D1U · ESM3-small-open (WT Ala/Gly)",
    )
    agg_2c = draw_preference_ring(
        axes2a[1, 0], d_2d1u_msr, "beyond",
        use_wt=False, max_dist=8.0, normalize=False,
        vmin=-0.08, vmax=0.08, cbar_ticks=[-0.08, -0.04, 0.0, 0.04, 0.08], extend="both",
        cbar_label="Latent δΔΔG residual (kcal/mol)",
        panel_label="c", panel_title="2D1U · ESM-MSR (MT pairs)",
    )
    agg_2d = draw_preference_ring(
        axes2a[1, 1], d_2d1u_zs, "beyond",
        use_wt=False, max_dist=8.0, normalize=False,
        vmin=-0.4, vmax=0.4, cbar_ticks=[-0.4, -0.2, 0.0, 0.2, 0.4], extend="both",
        cbar_label="δΔΔG residual (log-odds)",
        panel_label="d", panel_title="2D1U · ESM3-small-open (MT pairs)",
    )
    fig2a.subplots_adjust(left=0.07, right=0.94, top=0.92, bottom=0.07, wspace=0.40, hspace=0.30)
    _save_fig(fig2a, out_dir, "_biochem_case_study_2d1u_epi_rings")

    m_wt_2d1u = agg_2a[["aa_pair", "beyond"]].rename(columns={"beyond": "msr"}).merge(
        agg_2b[["aa_pair", "beyond"]].rename(columns={"beyond": "zs"}), on="aa_pair"
    )
    rho_wt_2d1u_msr_zs, _ = spearmanr(m_wt_2d1u["msr"], m_wt_2d1u["zs"])
    m_mt_2d1u_mz = agg_2c[["aa_pair", "beyond"]].rename(columns={"beyond": "msr"}).merge(
        agg_2d[["aa_pair", "beyond"]].rename(columns={"beyond": "zs"}), on="aa_pair"
    )
    rho_mt_2d1u_msr_zs, _ = spearmanr(m_mt_2d1u_mz["msr"], m_mt_2d1u_mz["zs"])

    ann2a = f"""Supplementary Figure — 2D1U Biochemical Pairwise Epistasis (δΔΔG) Preference Rings
=====================================================================================

Circular chord graphs of unordered amino-acid pair epistasis residuals on held-out domain 2D1U
(|i - j| > 1, closest heavy-atom distance <= 8 A; n = {len(d_2d1u_msr):,} doubles across 660 residue pairs).
Both models report per-domain floor-corrected latent epistasis residuals (delta delta delta G - E_d[delta delta delta G | wt_add],
via the canonical adaptive <=15-quantile-bin smoother, removing global diminishing returns) in native units (kcal/mol for ESM-MSR, log-odds for ESM3-small-open).
Edge widths scale linearly with log(pair_count) between each panel's minimum and maximum counts.

  - a. 2D1U (ESM-MSR 3-seed mean) native WT-WT interaction cycle via double-Ala/Ala->Gly truncation
       ({len(d_2d1u_ala):,} contacting pairs, {len(agg_2a)}/210 unique WT AA pairs).
  - b. 2D1U (ESM3-small-open, independent masking) native WT-WT double-Ala/Ala->Gly truncation
       ({len(d_2d1u_zs_ala):,} pairs; WT-pair Spearman vs ESM-MSR: rho = {rho_wt_2d1u_msr_zs:.3f}).
  - c. 2D1U (ESM-MSR 3-seed mean) exhaustive contacting mutant-pair epistasis residuals
       ({len(d_2d1u_msr):,} doubles, 210/210 MT AA pairs).
  - d. 2D1U (ESM3-small-open) exhaustive contacting mutant-pair epistasis residuals
       ({len(d_2d1u_zs):,} doubles, 210/210 MT AA pairs; MT-pair Spearman vs ESM-MSR: rho = {rho_mt_2d1u_msr_zs:.3f}).
"""
    atomic_write_text(ann_dir / "_biochem_case_study_2d1u_epi_rings.txt", ann2a)

    # ------------------------------------------------------------------
    # Figure 2B: MegaScale Test Set Epistasis Rings (2x2)
    # ------------------------------------------------------------------
    fig2b, axes2b = plt.subplots(2, 2, figsize=(12.8, 11.4), facecolor="white")
    agg_3a = draw_preference_ring(
        axes2b[0, 0], d_t33_msr_c, "beyond",
        use_wt=True, max_dist=8.0, normalize=False,
        vmin=-0.16, vmax=0.16, cbar_ticks=[-0.16, -0.08, 0.0, 0.08, 0.16], extend="both",
        cbar_label="Latent δΔΔG residual (kcal/mol)",
        panel_label="a", panel_title="33 test domains · ESM-MSR (WT Ala/Gly)",
    )
    agg_3b = draw_preference_ring(
        axes2b[0, 1], d_t33_zs_c, "beyond",
        use_wt=True, max_dist=8.0, normalize=False,
        vmin=-0.50, vmax=0.50, cbar_ticks=[-0.5, -0.25, 0.0, 0.25, 0.5], extend="both",
        cbar_label="δΔΔG residual (log-odds)",
        panel_label="b", panel_title="33 test domains · ESM3-small-open (WT Ala/Gly)",
    )
    agg_3c = draw_preference_ring(
        axes2b[1, 0], d_mega_exp, "msr_beyond",
        use_wt=False, max_dist=None, normalize=False,
        vmin=-0.25, vmax=0.25, cbar_ticks=[-0.25, -0.125, 0.0, 0.125, 0.25], extend="both",
        cbar_label="Latent δΔΔG residual (kcal/mol)",
        panel_label="c", panel_title="MegaScale test · ESM-MSR (MT pairs)",
    )
    agg_3d = draw_preference_ring(
        axes2b[1, 1], d_mega_exp, "dddG_satcorr",
        use_wt=False, max_dist=None, normalize=False,
        vmin=-0.40, vmax=0.40, cbar_ticks=[-0.4, -0.2, 0.0, 0.2, 0.4], extend="both",
        cbar_label="Sat.-corr. δΔΔG (kcal/mol)",
        panel_label="d", panel_title="MegaScale test · Experimental (MT pairs)",
    )
    fig2b.subplots_adjust(left=0.07, right=0.94, top=0.92, bottom=0.07, wspace=0.40, hspace=0.30)
    _save_fig(fig2b, out_dir, "_biochem_case_study_hr_megascale_epi_rings")

    m_wt_t33 = agg_3a[["aa_pair", "beyond"]].rename(columns={"beyond": "msr"}).merge(
        agg_3b[["aa_pair", "beyond"]].rename(columns={"beyond": "zs"}), on="aa_pair"
    )
    rho_wt_t33_msr_zs, _ = spearmanr(m_wt_t33["msr"], m_wt_t33["zs"])

    m_mt_mega = agg_3c[["aa_pair", "msr_beyond"]].merge(agg_3d[["aa_pair", "dddG_satcorr"]], on="aa_pair")
    rho_mt_mega_beyond, _ = spearmanr(m_mt_mega["msr_beyond"], m_mt_mega["dddG_satcorr"])

    agg_mt_lat_mega, _, _ = aggregate_preference_pairs(d_mega_exp, "combined_dddg_pred", use_wt=False, max_dist=None, normalize=False)
    m_mt_mega_lat = agg_mt_lat_mega[["aa_pair", "combined_dddg_pred"]].merge(agg_3d[["aa_pair", "dddG_satcorr"]], on="aa_pair")
    rho_mt_mega_lat, _ = spearmanr(m_mt_mega_lat["combined_dddg_pred"], m_mt_mega_lat["dddG_satcorr"])

    m_mt_2d1u_exp = agg_2c[["aa_pair", "beyond"]].merge(agg_3d[["aa_pair", "dddG_satcorr"]], on="aa_pair")
    rho_mt_2d1u_msr_exp, _ = spearmanr(m_mt_2d1u_exp["beyond"], m_mt_2d1u_exp["dddG_satcorr"])

    ann2b = f"""Supplementary Figure — MegaScale Test Set Biochemical Pairwise Epistasis (δΔΔG) Preference Rings
===================================================================================================

Held-out test-set comparison of unordered amino-acid pair epistasis residuals with near-complete 20-AA
pair coverage. Top row (a-b): exhaustive in silico WT-WT double-Ala/Ala->Gly scan across all 33 held-out
MegaScale test domains (dist <= 8 A, n = {len(d_t33_msr_c):,} pairs covering {len(agg_3a)}/210 unique WT AA pairs).
Bottom row (c-d): measured uncensored MegaScale test doubles (n = {len(d_mega_exp):,} uncensored doubles with uncensored
constituent singles across 13 domains, 210/210 MT AA pairs; exact match to Main Figure 2). Model panels use per-domain
adaptive floor-corrected latent epistasis residuals (<=15 quantile bins, >=25 doubles/bin per domain) conditioned strictly
on latent additive ddG (L_A + L_B); experimental panel d uses per-domain saturation-corrected residuals
(dddG_ML - E_d[dddG_ML | dG_wt + ddG_A + ddG_B]).

  - a. 33 test domains (ESM-MSR 3-seed mean) WT-WT double-Ala/Ala->Gly residuals ({len(agg_3a)}/210 WT pairs;
       WT Cys derives from a single test residue, 2WNM C53, n = 13 contacting pairs).
  - b. 33 test domains (ESM3-small-open) WT-WT double-Ala/Ala->Gly residuals (WT-pair Spearman vs ESM-MSR:
       rho = {rho_wt_t33_msr_zs:.3f}).
  - c. MegaScale test set measured doubles (ESM-MSR 3-seed mean, MT pairs, 210/210 pairs): edge-level Spearman
       vs saturation-corrected Experimental d is rho = {rho_mt_mega_beyond:.3f} (raw latent without beyond-global centering:
       rho = {rho_mt_mega_lat:.3f}).
  - d. MegaScale test set Experimental saturation-corrected epistasis (MT pairs, 210/210 pairs).
"""
    atomic_write_text(ann_dir / "_biochem_case_study_hr_megascale_epi_rings.txt", ann2b)

    # ------------------------------------------------------------------
    # Figure 4: 2D1U Distance Decay Hexbin + Marginal Histogram (1x2)
    # ------------------------------------------------------------------
    samp_msr = d_2d1u_msr_all[d_2d1u_msr_all["is_dist_sample"].astype(bool)].copy()
    samp_zs = d_2d1u_zs_all[d_2d1u_zs_all["is_dist_sample"].astype(bool)].copy()

    def _pad_ylim(s: pd.Series) -> tuple[float, float]:
        lo, hi = float(s.min()), float(s.max())
        pad = max(0.08 * (hi - lo), 0.1)
        return (lo - pad, hi + pad)

    fig4 = plt.figure(figsize=(14.8, 6.4), facecolor="white")
    outer4 = GridSpec(1, 2, figure=fig4, left=0.08, right=0.94, top=0.88, bottom=0.13, wspace=0.34)
    st_4a = draw_distance_decay(
        fig4, outer4[0, 0], samp_msr, "combined_dddg_pred",
        panel_label="a", panel_title="2D1U (uniform 20/pair) · ESM-MSR",
        y_label=r"Latent $\delta\Delta\Delta G$ (kcal/mol)",
        y_lim=_pad_ylim(samp_msr["combined_dddg_pred"]),
    )
    st_4b = draw_distance_decay(
        fig4, outer4[0, 1], samp_zs, "combined_dddg_pred",
        panel_label="b", panel_title="2D1U (uniform 20/pair) · ESM3-small-open",
        y_label=r"Latent $\delta\Delta\Delta G$ (log-odds)",
        y_lim=_pad_ylim(samp_zs["combined_dddg_pred"]),
    )
    _save_fig(fig4, out_dir, "_biochem_case_study_distance_decay")

    ann4 = f"""Supplementary Figure — Distance-Dependent Latent Epistasis Decay in 2D1U
=========================================================================

Hexbin log-density scatter of predicted latent epistasis (δΔΔG = combined_pred - [wtA + wtB]) against
closest inter-residue heavy-atom distance (Å, log scale) with running median and 10th/90th percentile
envelopes, paired with linear-count distance histograms on a uniform random sample across all 2,485
non-adjacent residue pairs of held-out domain 2D1U (20 doubles/pair, n = {int(st_4a['n']):,}). Vertical green
dotted line marks 8 Å.

  - a. 2D1U uniform random sample, ESM-MSR 3-seed mean: rho(|δΔΔG|, d) = {st_4a['rho_abs_dist']:+.3f},
       mean |δΔΔG| = {st_4a['mean_abs_le6']:.3f} (<=6 Å) vs {st_4a['mean_abs_gt15']:.3f} (>15 Å) kcal/mol.
  - b. 2D1U uniform random sample, ESM3-small-open (independent-masked true zero-shot):
       rho(|δΔΔG|, d) = {st_4b['rho_abs_dist']:+.3f}, mean |δΔΔG| = {st_4b['mean_abs_le6']:.3f} (<=6 Å) vs
       {st_4b['mean_abs_gt15']:.3f} (>15 Å) log-odds.
"""
    atomic_write_text(ann_dir / "_biochem_case_study_distance_decay.txt", ann4)

    # ------------------------------------------------------------------
    # Figure 5: MegaScale Train vs. Test Pair Distance & Sat.-Corr. Epistasis (2x2)
    # ------------------------------------------------------------------
    df_tt = _load_or_build_megascale_train_test_doubles(screen_dir, _REPO_ROOT)
    fig5, st_5 = draw_megascale_train_test_distributions(df_tt)
    _save_fig(fig5, out_dir, "_biochem_case_study_hr_megascale_dist_epi")

    ann5 = f"""Supplementary Figure — MegaScale Train vs. Test Pair Distance and Saturation-Corrected Epistasis
====================================================================================================

Empirical joint comparison of measured MegaScale double mutants in the homology-restricted training
split (n = {int(st_5['n_train']):,} doubles across {int(st_5['n_pairs_train'])} unique position pairs) and
test split (n = {int(st_5['n_test']):,} doubles across {int(st_5['n_pairs_test'])} unique position pairs),
computing closest inter-residue heavy-atom distance from AlphaFold structures and adaptive per-domain
saturation-corrected epistasis residuals (dddG_ML - E_d[dddG_ML | dG_wt + ddG_A + ddG_B], <=15 quantile bins,
>=25 doubles/bin per domain, matching Main Figure 2e).

  - a. Percentage histogram of unique position-pair closest heavy-atom distances (0.5 Å bins).
       Train spans {df_tt.loc[df_tt['split']=='train', 'dist'].min():.2f}-{st_5['dist_max_train']:.2f} Å
       (median {st_5['dist_med_train']:.2f} Å; {int(st_5['n_pairs_gt8_train'])} pairs > 8 Å), whereas measured
       Test doubles lie strictly within {df_tt.loc[df_tt['split']=='test', 'dist'].min():.2f}-{st_5['dist_max_test']:.2f} Å
       (median {st_5['dist_med_test']:.2f} Å; 0 pairs > 8 Å).
  - b. Normalized density of saturation-corrected experimental epistasis (solid) alongside raw measured
       dddG_ML (dashed), illustrating removal of the +0.8–0.9 kcal/mol floor-saturation shift and close
       distributional agreement between Train and Test residuals.
  - c. Train saturation-corrected epistasis vs. closest heavy-atom distance (hexbin log-count):
       rho(|r|, d) = {st_5['rho_abs_train']:+.3f}, mean |r| = {st_5['mean_abs_le4_train']:.3f} (<= 4 Å) vs
       {st_5['mean_abs_gt8_train']:.3f} (> 8 Å) kcal/mol.
  - d. Test saturation-corrected epistasis vs. closest heavy-atom distance on identical axes
       (rho(|r|, d) = {st_5['rho_abs_test']:+.3f}, mean |r| = {st_5['mean_abs_le4_test']:.3f} <= 4 Å;
       shaded region marks absence of measured test pairs beyond {st_5['dist_max_test']:.1f} Å).
"""
    atomic_write_text(ann_dir / "_biochem_case_study_hr_megascale_dist_epi.txt", ann5)

    # ------------------------------------------------------------------
    # Summary CSV (top transitions, pairs, correlations, decay & train/test stats)
    # ------------------------------------------------------------------
    s_grp = s_2d1u_msr.groupby(["wt1", "mut1"])["combined_pred"].mean().reset_index()
    s_grp = s_grp[s_grp["wt1"] != s_grp["mut1"]]
    for _, r in s_grp.sort_values("combined_pred", ascending=False).head(15).iterrows():
        summary_rows.append({"section": "2d1u_top_stabilizing_single", "pair": f"{r['wt1']}->{r['mut1']}", "value": float(r["combined_pred"]), "count": np.nan})
    for _, r in s_grp.sort_values("combined_pred", ascending=True).head(15).iterrows():
        summary_rows.append({"section": "2d1u_top_destabilizing_single", "pair": f"{r['wt1']}->{r['mut1']}", "value": float(r["combined_pred"]), "count": np.nan})
    for _, r in agg_2a.sort_values("beyond", ascending=False).head(15).iterrows():
        summary_rows.append({"section": "2d1u_ala_top_pos_epi_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_2a.sort_values("beyond", ascending=True).head(15).iterrows():
        summary_rows.append({"section": "2d1u_ala_top_neg_epi_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_2c.sort_values("beyond", ascending=False).head(15).iterrows():
        summary_rows.append({"section": "2d1u_mt_top_pos_epi_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_2c.sort_values("beyond", ascending=True).head(15).iterrows():
        summary_rows.append({"section": "2d1u_mt_top_neg_epi_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_3a.sort_values("beyond", ascending=False).head(15).iterrows():
        summary_rows.append({"section": "test33_ala_top_pos_epi_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_3a.sort_values("beyond", ascending=True).head(15).iterrows():
        summary_rows.append({"section": "test33_ala_top_neg_epi_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_3c.sort_values("msr_beyond", ascending=False).head(15).iterrows():
        summary_rows.append({"section": "mega_mt_top_pos_epi_msr_beyond", "pair": "-".join(r["aa_pair"]), "value": float(r["msr_beyond"]), "count": int(r["pair_count"])})
    for _, r in agg_3d.sort_values("dddG_satcorr", ascending=False).head(15).iterrows():
        summary_rows.append({"section": "mega_mt_top_pos_epi_exp_satcorr", "pair": "-".join(r["aa_pair"]), "value": float(r["dddG_satcorr"]), "count": int(r["pair_count"])})

    for name, val in [
        ("cell_r_megascale_esm_msr_latent_vs_exp", r_msr_exp),
        ("cell_rho_megascale_esm_msr_latent_vs_exp", rho_msr_exp),
        ("cell_r_megascale_esm_msr_tobit_vs_exp", r_tob_exp),
        ("cell_rho_megascale_esm_msr_tobit_vs_exp", rho_tob_exp),
        ("cell_delta_tobit_minus_exp_mean", delta_mean),
        ("cell_delta_tobit_minus_exp_sd", delta_sd),
        ("cell_r_megascale_esm3_zs_vs_exp", r_zs_exp),
        ("cell_rho_megascale_esm3_zs_vs_exp", rho_zs_exp),
        ("cell_rho_2d1u_vs_megascale_esm_msr", rho_2d1u_mega),
        ("cell_r_2d1u_esm_msr_vs_2d1u_exp", r_2d1u_exp),
        ("cell_rho_2d1u_esm_msr_vs_2d1u_exp", rho_2d1u_exp),
        ("edge_rho_wt_ala_2d1u_msr_vs_esm3_zs", rho_wt_2d1u_msr_zs),
        ("edge_rho_mt_2d1u_msr_vs_esm3_zs", rho_mt_2d1u_msr_zs),
        ("edge_rho_wt_ala_test33_msr_vs_esm3_zs", rho_wt_t33_msr_zs),
        ("edge_rho_mt_2d1u_msr_beyond_vs_exp_satcorr", rho_mt_2d1u_msr_exp),
        ("edge_rho_mt_mega_msr_beyond_vs_exp_satcorr", rho_mt_mega_beyond),
        ("edge_rho_mt_mega_msr_latent_vs_exp_satcorr", rho_mt_mega_lat),
        ("dist_rho_abs_2d1u_msr", st_4a["rho_abs_dist"]),
        ("dist_rho_abs_2d1u_zs", st_4b["rho_abs_dist"]),
        ("megascale_train_dist_rho_abs", st_5["rho_abs_train"]),
        ("megascale_test_dist_rho_abs", st_5["rho_abs_test"]),
        ("megascale_train_mean_abs_le4", st_5["mean_abs_le4_train"]),
        ("megascale_train_mean_abs_gt8", st_5["mean_abs_gt8_train"]),
        ("megascale_test_mean_abs_le4", st_5["mean_abs_le4_test"]),
    ]:
        summary_rows.append({"section": "correlation_or_metric", "pair": name, "value": float(val), "count": np.nan})

    atomic_to_csv(pd.DataFrame(summary_rows), src_dir / "_biochem_case_study_summary.csv", index=False)
    print(f"Wrote 5 supplementary figures + annotations + summary CSV to {out_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build resurrected biochemical case-study supplementary figures.")
    p.add_argument(
        "--screen_dir",
        type=Path,
        default=MSR_ROOT / "external_results/case_study_2d1u",
    )
    p.add_argument("--msr_root", type=Path, default=MSR_ROOT)
    p.add_argument("--out_dir", type=Path, default=SUPPLEMENTARY_FIGS_DIR)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_all(args.screen_dir, args.msr_root, args.out_dir)
