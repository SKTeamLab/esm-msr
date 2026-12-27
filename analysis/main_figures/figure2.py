#!/usr/bin/env python3
"""Build Main-Text Figure 2 (`analysis/results/00_main_text_figs/figure2.{png,pdf}`).

Layout (1:1 square canvas):
  - Left column (a, b, c stacked vertically):
      a. Epistasis thermodynamic-cycle schematic (`_assets/epistasis_cycles_split.svg`).
      b. Label ΔG_additive vs δΔΔG density scatter with assay floor (`y = -x`, `dG_AB = 0`) and
         reporting cutoff (`y = -x - 1`, `dG_AB = -1`).
      c. Measured epistasis types as a function of label additive expectation ΔG
         (`alt_observed_additive_dG.csv`: `ΔG_wt + ΔΔG_A + ΔΔG_B`).
  - Right column (d, e, mini-f, g, h — unified domain-grouped epistasis-level subfigures):
      Each scored subfigure (d, e, g, h) unites its residual-decomposition & 2-way OLS variance-explained
      schematic (left) with its horizontal bar benchmark (right), with a half-height intermediate mini-panel
      (f) explicitly illustrating within-domain site-pair centering (−9.4% variance) between e and g:
      d. Raw non-additivity (`naive_rho`, per-domain mean).
      e. Floor-corrected epistasis (`beyond_rho`, per-domain floor smoother + per-domain mean).
      f. Site-pair centering (intermediate residualization step; −9.4% variance, not benchmarked).
      g. Partner level (`line_rho`, site-pair-centered partner offsets, per-domain mean).
      h. Mutant interaction level (`cell_mag_pooled`, double-centered cells, per-domain mean).

Usage:
    PYTHONPATH=src:analysis python -m analysis.main_figures.figure2
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, linregress, pearsonr, spearmanr

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M, style
from msr_analysis.paths import REPO_ROOT, df_meets_min_B, results_dir
from pipelines._tsu_common import load_tsu_test_frame
from pipelines import p06_epistasis_hierarchy as p06
from pipelines import p07_epistasis_mechanisms as p07


def _render_svg_to_rgb(svg_path: Path, scale: float = 3.0) -> np.ndarray:
    """Render any SVG (supporting numeric width/height or viewBox with 100%) to a white-backed RGB array."""
    svg_text = svg_path.read_text(encoding='utf-8')
    root = ET.fromstring(svg_text)
    vb_attr = root.attrib.get('viewBox')
    w_attr = root.attrib.get('width', '')
    h_attr = root.attrib.get('height', '')

    if vb_attr:
        vb = [float(x) for x in vb_attr.replace(',', ' ').split()]
        w, h = int(round(vb[2])), int(round(vb[3]))
        if '%' in w_attr or not w_attr:
            svg_text = svg_text.replace(f'width="{w_attr}"', f'width="{w}"', 1) if w_attr else svg_text
        if '%' in h_attr or not h_attr:
            svg_text = svg_text.replace(f'height="{h_attr}"', f'height="{h}"', 1) if h_attr else svg_text
    else:
        w, h = int(round(float(w_attr))), int(round(float(h_attr)))

    rsvg = ctypes.CDLL('librsvg-2.so.2')
    cairo = ctypes.CDLL('libcairo.so.2')
    rsvg.rsvg_handle_new_from_data.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    rsvg.rsvg_handle_new_from_data.restype = ctypes.c_void_p
    rsvg.rsvg_handle_render_cairo.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    rsvg.rsvg_handle_render_cairo.restype = ctypes.c_int
    cairo.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cairo.cairo_image_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p]
    cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_scale.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    cairo.cairo_surface_write_to_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png.restype = ctypes.c_int
    cairo.cairo_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_destroy.argtypes = [ctypes.c_void_p]

    svg_bytes = svg_text.encode('utf-8')
    err = ctypes.c_void_p()
    handle = rsvg.rsvg_handle_new_from_data(svg_bytes, len(svg_bytes), ctypes.byref(err))
    if not handle:
        raise RuntimeError(f'librsvg failed to parse {svg_path}')

    pw, ph = int(round(w * scale)), int(round(h * scale))
    with tempfile.TemporaryDirectory(prefix='esm_msr_fig2_') as tmpdir:
        png_path = Path(tmpdir) / f'{svg_path.stem}.png'
        surf = cairo.cairo_image_surface_create(0, pw, ph)
        cr = cairo.cairo_create(surf)
        cairo.cairo_scale(cr, ctypes.c_double(scale), ctypes.c_double(scale))
        ok = rsvg.rsvg_handle_render_cairo(handle, cr)
        if not ok:
            raise RuntimeError(f'librsvg failed to render {svg_path}')
        cairo.cairo_surface_write_to_png(surf, str(png_path).encode('utf-8'))
        cairo.cairo_destroy(cr)
        cairo.cairo_surface_destroy(surf)
        with Image.open(png_path) as im:
            rgba = im.convert('RGBA')
            bg = Image.new('RGB', rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            return np.asarray(bg)


def _draw_panel_b_scatter(ax: plt.Axes, cax: plt.Axes, split: str = 'capped') -> int:
    """Draw Panel b: ΔG_additive vs measured δΔΔG density scatter with y=-x and y=-x-1 lines."""
    fr, _ = load_tsu_test_frame(split=split)
    sp = fr.spine
    m = p07.epi_rows(fr)
    y = sp['dddG_ML'].to_numpy(float)
    x = sp['dG_wt'].to_numpy(float) + sp['ddG_additive_ML'].to_numpy(float)
    ok = m & np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]

    rng = np.random.default_rng(0)
    sub = rng.choice(len(xv), min(4000, len(xv)), replace=False)
    kde = gaussian_kde(np.vstack([xv[sub], yv[sub]]))
    z = kde(np.vstack([xv, yv]))
    order = np.argsort(z)
    sc = ax.scatter(xv[order], yv[order], c=z[order], s=4.5, alpha=0.45, cmap='plasma', rasterized=True, lw=0)

    cb = plt.colorbar(sc, cax=cax)
    cb.set_label('density', fontsize=16.6, labelpad=4)
    cb.ax.tick_params(labelsize=15.0)

    lo = min(float(np.percentile(xv, 0.2)), -3.6)
    hi = max(float(np.percentile(xv, 99.8)), 3.9)
    ylo = min(float(np.percentile(yv, 0.2)), -4.3)
    yhi = max(float(np.percentile(yv, 99.8)), 4.9)
    ax.set_xlim(lo, hi)
    ax.set_ylim(ylo, yhi)

    xx = np.array([lo, hi])
    ax.plot(xx, -xx, color='#c0392b', ls='--', lw=1.5, zorder=4, label=r'$y = -x\ (\Delta G_{AB} = 0)$')
    ax.plot(xx, -xx - 1.0, color='#c0392b', ls=':', lw=1.5, zorder=4, label=r'$y = -x - 1\ (\Delta G_{AB} = -1)$')

    gt1 = xv > 1.0
    fit_gt1 = linregress(xv[gt1], yv[gt1])
    xx_ext = np.array([lo, 1.0])
    yy_ext = fit_gt1.slope * xx_ext + fit_gt1.intercept
    xx_gt1 = np.array([1.0, hi])
    yy_gt1 = fit_gt1.slope * xx_gt1 + fit_gt1.intercept
    ax.plot(np.array([lo, hi]), fit_gt1.slope * np.array([lo, hi]) + fit_gt1.intercept,
            color='white', ls='-', lw=3.0, alpha=0.80, zorder=4.8)
    ax.plot(xx_ext, yy_ext, color='#1d4ed8', ls=':', lw=2.0, zorder=5)
    slope_str = f'-{abs(fit_gt1.slope):.2f}' if fit_gt1.slope < 0 else f'{fit_gt1.slope:.2f}'
    int_str = f'+ {fit_gt1.intercept:.2f}' if fit_gt1.intercept >= 0 else f'- {abs(fit_gt1.intercept):.2f}'
    ax.plot(xx_gt1, yy_gt1, color='#1d4ed8', ls='--', lw=2.0, zorder=5,
            label=rf'$y = {slope_str}x {int_str}\ (\Delta G_{{\mathrm{{add}}}} > 1)$')

    rho_v = float(spearmanr(xv, yv)[0])
    r_v = float(pearsonr(xv, yv)[0])
    ax.text(
        0.96, 0.96,
        f'ρ = {rho_v:.2f}\nr = {r_v:.2f}\nn = {len(xv):,}',
        transform=ax.transAxes, va='top', ha='right', fontsize=15.4,
        bbox=dict(boxstyle='round,pad=0.26', fc='white', ec='#bbbbbb', alpha=0.92),
        zorder=6,
    )
    ax.legend(loc='lower left', fontsize=14.85, frameon=False, handlelength=0.95, handletextpad=0.25, labelspacing=0.16, borderpad=0.12, borderaxespad=0.14)
    ax.set_xlabel(r'$\Delta G_{\mathrm{add}} = \Delta G_{\mathrm{wt}} + \Delta\Delta G_A + \Delta\Delta G_B$' + '\n(kcal/mol)', fontsize=17.0, linespacing=1.10)
    ax.set_ylabel('measured δΔΔG (kcal/mol)', fontsize=17.6)
    ax.tick_params(labelsize=15.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return len(xv)


def _draw_panel_c_types(ax_top: plt.Axes, ax_bot: plt.Axes, split: str = 'capped') -> float:
    """Draw Panel c: measured epistasis types by label additive expectation ΔG (alt_observed_additive_dG.csv)."""
    csv_path = results_dir('epistasis', split=split, create=False) / 'alt_observed_additive_dG.csv'
    df = pd.read_csv(csv_path)
    bins = list(dict.fromkeys(df['z_bin'].tolist()))
    nb = len(bins)
    xs = np.arange(nb)

    bottom = np.zeros(nb)
    tot_n = df.groupby('type')['n'].sum()
    grand_n = float(tot_n.sum())
    floor_share_total = float((df['share_floor_decides'] * df['n_bin']).sum() / max(df.groupby('z_bin')['n_bin'].first().sum(), 1))

    for t_idx, t_name in enumerate(p07.EPI_TYPES):
        sub = df[df['type'] == t_name].set_index('z_bin').reindex(bins)
        sh = sub['share'].to_numpy(float)
        ax_top.bar(xs, sh, bottom=bottom, color=p07.EPI_COLOURS[t_idx], width=0.88,
                   edgecolor='white', lw=0.35)
        bottom += sh

    ax_top.set_ylim(0, 1)
    ax_top.set_ylabel('fraction of doubles', fontsize=17.6)
    ax_top.tick_params(axis='y', labelsize=15.2)
    ax_top.tick_params(axis='x', labelbottom=False)
    ax_top.spines['top'].set_visible(False)
    ax_top.spines['right'].set_visible(False)

    _short_epi_names = [
        'implausible',
        'compensation',
        'weak pos.',
        'near-neutral',
        'weak neg.',
        'clash / neg.',
    ]
    handles = [
        Patch(fc=p07.EPI_COLOURS[i], ec='#999999', lw=0.4,
              label=f'{_short_epi_names[i]} ({p07.EPI_RANGES[i].replace(" ", "")}; {100.0 * tot_n.get(p07.EPI_TYPES[i], 0) / grand_n:.0f}%)')
        for i in range(len(p07.EPI_TYPES))
    ]
    ax_top.legend(
        handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.04),
        ncol=1, fontsize=15.0, frameon=True,
        facecolor='white', framealpha=0.96, edgecolor='#cccccc',
        handlelength=1.0, handletextpad=0.35,
        labelspacing=0.14, borderpad=0.24,
    )

    bin_df = df.groupby('z_bin', sort=False).first().reindex(bins)
    n_neg = bin_df['n_net_ddG_additive_negative'].to_numpy(float)
    n_pos = bin_df['n_net_ddG_additive_positive'].to_numpy(float)
    ax_bot.bar(xs - 0.19, n_neg, width=0.36, color='#888888', label="singles' ΣΔΔG < 0")
    ax_bot.bar(xs + 0.19, n_pos, width=0.36, color='#222222', label="singles' ΣΔΔG > 0")
    ax_bot.set_yscale('log')
    ax_bot.set_ylim(1.0, max(float(np.nanmax(n_neg)), float(np.nanmax(n_pos))) * 2.5)
    ax_bot.set_ylabel('n', fontsize=17.6)
    ax_bot.set_xlabel(r'additive $\Delta G = \Delta G_{\mathrm{wt}} + \Delta\Delta G_A + \Delta\Delta G_B$' + '\n(kcal/mol)', fontsize=17.0, linespacing=1.10)
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(bins, rotation=45, ha='right', fontsize=15.0)
    ax_bot.tick_params(axis='y', labelsize=15.0)
    ax_bot.spines['top'].set_visible(False)
    ax_bot.spines['right'].set_visible(False)
    ax_bot.legend(
        loc='lower center', bbox_to_anchor=(0.50, 1.04), ncol=2,
        fontsize=14.9, frameon=False,
        handlelength=1.0, handletextpad=0.30, columnspacing=0.75, borderpad=0.06,
    )
    return floor_share_total


def build_figure2(*, split: str = 'capped', B: int = 10_000, cycles_scale: float = 4.0, levels_scale: float = 3.0) -> Path:
    """Build and save Main-Text Figure 2 (`00_main_text_figs/figure2.{png,pdf}`)."""
    supp_dir = results_dir('supplementary_figs', create=False)
    dual_csv = supp_dir / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv'
    fb_csv = supp_dir / 'fig5_epistasis_levels_p0_bootstrap_test.csv'
    src_csv = dual_csv if dual_csv.exists() else fb_csv
    T_p0 = pd.read_csv(src_csv) if src_csv.exists() else None
    if not df_meets_min_B(T_p0, B):
        print(f'[main_figures:figure2] Refreshing p06 hierarchy cache at B={B:,} (missing or B < {B:,})')
        p06.run_hierarchy_and_composite(B=B, split=split, splits=('test',))
        src_csv = dual_csv if dual_csv.exists() else fb_csv
        T_p0 = pd.read_csv(src_csv)

    p0_entries = p06.hier_entries_deployed_compact()

    img_a = _render_svg_to_rgb(REPO_ROOT / '_assets' / 'epistasis_cycles_split.svg', scale=cycles_scale)
    img_rhs = _render_svg_to_rgb(REPO_ROOT / '_assets' / 'epistasis_levels_unified_4plus1.svg', scale=levels_scale)

    # Balanced near-square canvas (21.0 x 20.6 in -> 180 x 176.6 mm at print width) for Panels a-c (left) and d-h (right)
    fig = plt.figure(figsize=(21.0, 20.6), facecolor='white')

    # --- Draw Right column (d, e, mini-f, g, h unified cards: 1388 x 1968) FIRST to lock exact vertical bounds ---
    gs_rhs = fig.add_gridspec(1, 1, left=0.336, right=0.996, top=0.988, bottom=0.012)
    ax_rhs = fig.add_subplot(gs_rhs[0, 0])
    ax_rhs.imshow(img_rhs, interpolation='lanczos')
    ax_rhs.set_axis_off()

    fig.canvas.draw()
    pr_box = ax_rhs.get_position()

    svg_w, svg_h = 1388.0, 1968.0
    # Cards: d (full), e (full), f (mini site-pair centering), g (full), h (full + 60px bottom padding for x-axis inside card)
    svg_all_cards = [
        ('d', 6.0, 392.0),
        ('e', 430.0, 392.0),
        ('f', 854.0, 198.0),
        ('g', 1084.0, 392.0),
        ('h', 1508.0, 452.0),
    ]
    # Keep identical 328px plot height for all 4 scored cards (h's extra 60px at bottom holds its x-ticks + xlabel inside card h)
    svg_scored_cards_y = [(6.0, 392.0), (430.0, 392.0), (1084.0, 392.0), (1508.0, 392.0)]
    y_d_top = pr_box.y1 - pr_box.height * (6.0 / svg_h)
    y_h_bot = pr_box.y1 - pr_box.height * ((1508.0 + 452.0) / svg_h)
    span_y = y_d_top - pr_box.y0

    # --- Left column (a, b, c with aligned right edges and crisp gutter before d-h) ---
    gs_a = fig.add_gridspec(1, 1, left=0.010, right=0.296, top=y_d_top, bottom=y_d_top - 0.252 * span_y)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_a.imshow(img_a, interpolation='lanczos')
    ax_a.set_anchor('N')
    ax_a.set_axis_off()

    gs_b = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.050], wspace=0.050,
                            left=0.060, right=0.274, top=y_d_top - 0.278 * span_y, bottom=y_d_top - 0.484 * span_y)
    ax_b = fig.add_subplot(gs_b[0, 0])
    cax_b = fig.add_subplot(gs_b[0, 1])
    n_epi = _draw_panel_b_scatter(ax_b, cax_b, split=split)

    # Panel c: leave room above ax_c_top for the 1-column category legend and between ax_c_top/ax_c_bot for the sign legend
    gs_c = fig.add_gridspec(2, 1, height_ratios=[2.25, 0.95], hspace=0.29,
                            left=0.060, right=0.296, top=y_d_top - 0.672 * span_y, bottom=y_h_bot + 0.044)
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c_bot = fig.add_subplot(gs_c[1, 0], sharex=ax_c_top)
    floor_share = _draw_panel_c_types(ax_c_top, ax_c_bot, split=split)

    # Place the 4 horizontal bar axes cleanly in the MIDDLE slot (x=450..1020) of scored cards d, e, g, h
    # Model label column x=450..670 (220px for 190px 'Mutate Everything' -> 30px clear of div_l)
    ax_x0 = pr_box.x0 + pr_box.width * (670.0 / svg_w)
    ax_w = pr_box.width * (298.0 / svg_w)
    axes_dg = np.empty(4, dtype=object)
    for i, (cy, ch) in enumerate(svg_scored_cards_y):
        ax_y_top = pr_box.y1 - pr_box.height * ((cy + 54.0) / svg_h)
        ax_y_bot = pr_box.y1 - pr_box.height * ((cy + ch - 10.0) / svg_h)
        axes_dg[i] = fig.add_axes([ax_x0, ax_y_bot, ax_w, ax_y_top - ax_y_bot])
    for i in range(1, 4):
        axes_dg[i].sharex(axes_dg[0])
    # Stack Panel d's bar-chart legend right above Domain 1/2/M inside the stepped-divider pocket (x_svg=298..442)
    p06._draw_hierarchy_axes_horizontal(
        axes_dg, T_p0, p0_entries, p06.LEVELS_CELL_MAG,
        overlay_sub0=True, yt_fontsize=14.85, xt_fontsize=15.0, xlab_fontsize=16.2,
        cat_fontsize=14.85, group_gap=0.72, annotate_values=False,
        show_titles=False, transparent_bg=True, legend_in_header=False,
        legend_fontsize=14.85, legend_loc='upper right', legend_bbox=(-0.692, 0.968),
    )

    # Report ΔG_add > 0 p_IUT centered in each scored card header directly above the middle bar plot
    p2e_csv = results_dir('main_text_figs', create=False) / 'pvalues' / 'figure2e_epistasis_hierarchy_pvalues.csv'
    if p2e_csv.exists():
        df_p2e = pd.read_csv(p2e_csv)
        iut2 = df_p2e[df_p2e['test_type'] == 'iut_beats_all_clean'].set_index('subset_or_metric')['p_one_sided_uncorrected']

        def _fmt_p2(p: float, B_val: int) -> str:
            min_p = 1.0 / max(B_val + 1, 1)
            if B_val >= 10000 and p <= 1.5 * min_p:
                return '<10^{-4}'
            if B_val >= 1000 and p <= 1.5 * min_p:
                return '<10^{-3}'
            if p < 0.01:
                return f'={p:.4f}'
            if p < 0.10:
                return f'={p:.3f}'
            return f'={p:.2f}'

        # (subset_key_gt0, header_bg_hex, title_text_hex)
        level_hdr_specs = [
            ('naive_rho_sub0 (dG_add_gt0)', '#f1f5f9', '#334155'),
            ('beyond_rho_sub0 (dG_add_gt0)', '#eff6ff', '#1d4ed8'),
            ('line_rho_sub0 (dG_add_gt0)', '#ecfdf5', '#047857'),
            ('cell_mag_pooled_sub0 (dG_add_gt0)', '#f5f3ff', '#6d28d9'),
        ]
        B_p2e = int(df_p2e['B'].iloc[0]) if 'B' in df_p2e.columns and len(df_p2e) else int(T_p0['B'].iloc[0])
        x_pos_mid = pr_box.x0 + pr_box.width * (819.0 / svg_w)
        for (cy, _ch), (k_gt0, hdr_bg, hdr_col) in zip(svg_scored_cards_y, level_hdr_specs):
            p_gt0 = float(iut2.get(k_gt0, np.nan))
            if np.isfinite(p_gt0):
                y_pos = pr_box.y1 - pr_box.height * ((cy + 24.0) / svg_h)
                fig.text(
                    x_pos_mid, y_pos,
                    rf'($\Delta G_{{\mathrm{{add}}}}>0$: $p_{{\mathrm{{IUT}}}}{_fmt_p2(p_gt0, B_p2e)}$)',
                    ha='center', va='center',
                    fontsize=15.0, fontweight='semibold', color=hdr_col,
                    bbox=dict(fc=hdr_bg, ec='none', pad=0.14),
                    zorder=10,
                )

    # --- Nature-style sub-figure annotations: a, b, c (left stack), d, e, f (mini), g, h (right stack) ---
    fig.canvas.draw()
    y_top_lbl = y_d_top + 0.004
    fig.text(0.004, y_top_lbl, 'a', ha='left', va='top', fontsize=24.0, fontweight='bold')
    fig.text(0.004, y_d_top - 0.268 * span_y, 'b', ha='left', va='top', fontsize=24.0, fontweight='bold')
    fig.text(0.004, y_d_top - 0.546 * span_y, 'c', ha='left', va='top', fontsize=24.0, fontweight='bold')
    for letter, cy, _ in svg_all_cards:
        y_card_top = pr_box.y1 - pr_box.height * (cy / svg_h) + 0.004
        fig.text(pr_box.x0 - 0.017, y_card_top, letter, ha='left', va='top', fontsize=24.0, fontweight='bold')

    out_path = results_dir('main_text_figs') / 'figure2'
    style.save(fig, out_path)

    # Write separate combined + per-panel caption text (no figure text/titles embedded in image)
    nd = int(T_p0['n_domains'].iloc[0])
    B_val = int(T_p0['B'].iloc[0])
    ann_dir = results_dir('main_text_figs') / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    note2 = (
        f'Figure 2 — Epistasis thermodynamic cycles, assay-floor saturation, and domain-grouped residual hierarchy\n'
        f'========================================================================================================\n\n'
        f'a. Thermodynamic-cycle schematic of epistasis types (top: weak positive A, additive B, strong negative/clash C; bottom: strong positive/compensation D, additive E, weak negative F).\n'
        f'b. Homology-Restricted MegaScale test doubles with both singles measured (n = {n_epi:,}, {nd} domains): unfolded-state floor (y = -x) and assay cutoff (y = -x - 1) induce a strong negative trend (rho = -0.64), whereas the OLS best-fit line for unsaturated doubles with dG_add > 1 (blue dashed, extrapolated backward in blue dots; n = 3,907, y = -0.13x + 0.51, rho = -0.12) is nearly flat.\n'
        f'c. Share of measured epistasis types across label additive expectation bins dG_add = dG_wt + ddG_A + ddG_B (bottom: log-scale counts split by sign of singles\' summed ddG).\n'
        f'd–h. Domain-grouped epistasis residual hierarchy uniting nested 2-way OLS variance and residual decomposition schematics (left and right of each card) with four benchmarked per-domain performance bar panels (middle of panels d, e, g, h; unlinked latent scale; mean per-domain Spearman\'s rho across {nd} test domains; B = {B_val:,} joint domain x replicate bootstrap; vertical black ticks: unsaturated subset dG_add > 0; vertical red dotted line in d: -dG_add floor ceiling; 0-shot = Zero-shot, Transfer = MegaScale-retrained, Sup. = Supervised not trained on MegaScale): '
        f'(d) raw non-additivity evaluated per domain (67.8% per-domain assay floor variance), '
        f'(e) floor-corrected epistasis subtracting a per-domain adaptive piecewise-linear smoother (<=15 quantile bins, >=25 doubles/bin) on measured dG_add = dG_wt + ddG_A + ddG_B (32.2% remaining non-floor variance) and on each model\'s predicted additive singles sum ddG\'_A + ddG\'_B — because dG_wt is constant within each domain, measured and predicted conditioning match identically and the trivial -dG_add floor control collapses to exactly 0.000, '
        f'(f) site-pair centering (intermediate residualization step, not scored): subtracts the mean residual of each mutated site pair (i, j) within each domain, removing constant site-pair offsets (9.4% total variance) prior to partner and interaction isolation, '
        f'(g) partner level across site-pair-centered row/column main effects (>=3 doubles per row/col; 15.5% total variance) evaluated per domain, and '
        f'(h) mutant interaction level (finest; noisy) across NaN-aware double-centered mutant-pair cells per domain using per-domain floor-corrected measured residuals r against UNSMOOTHED predicted epistasis d\' (7.3% total variance, of which 3.4-5.1% [46-69% of slice] is estimated assay noise). '
        f'See Supplementary Fig. S26 (fig:si_epistasis_ablations) for ESM-MSR ablations across all four benchmarked epistasis levels and Supplementary Table S26 (tab:si_epistasis_smoother_sensitivity) for sensitivity comparing per-domain vs. global-pooled smoothers.\n'
    )
    from msr_analysis.paths import atomic_write_text
    atomic_write_text(ann_dir / 'figure2.txt', note2)
    panel_notes = {
        'figure2_panel_d.txt': (
            "Figure 2, Panel d — Level 1: Raw non-additivity decomposition and benchmark\n"
            "===========================================================================\n\n"
            f"Left: schematic of per-domain raw departure from additivity. Middle: mean per-domain Spearman's rho across {nd} Homology-Restricted MegaScale test domains on raw pairwise epistasis (δΔΔG = ΔΔG_AB - ΔΔG_A - ΔΔG_B; n = 12,455 doubles with both singles measured; unlinked latent scale; B = {B_val:,} joint domain x replicate bootstrap; 3 replicates averaged for transfer models, 3-iter Rosetta, and ProteinMPNN's 3 stochastic decoding-order replicate seeds; 0-shot = Zero-shot, Transfer = MegaScale-retrained, Sup. = Supervised not trained on MegaScale) under the deployed cross-view epistasis definition (Dual_AB - WT_add for ProSST and ESM-MSR; Two-shot_AB - One-shot_add for ProteinMPNN; Indep._AB - Masked_add for ESM3-small-open; Stage 2_AB - Stage 1_add for Mutate Everything; -D_AB - 1_add for ThermoMPNN; -multi_AB - 1_add for SPURS; AB - add for GeoDDG-3D and Rosetta). Vertical black ticks show the unsaturated subset (ΔG_add > 0); the vertical red dotted line marks the -ΔG_add floor ceiling. Right: epistasis definition and nested 2-way OLS total variance partition (67.8% per-domain floor trend, 9.4% within-domain site-pair, 15.5% partner, 7.3% mutant interaction + noise).\n"
        ),
        'figure2_panel_e.txt': (
            "Figure 2, Panel e — Level 2: Per-domain floor-corrected epistasis decomposition and benchmark\n"
            "=============================================================================================\n\n"
            f"Left: schematic of per-domain floor curve subtraction yielding flattened residuals (r, r'). Middle: mean per-domain Spearman's rho on per-domain floor-corrected epistasis residuals using an adaptive quantile-bin piecewise-linear smoother (<=15 bins, >=25 doubles/bin) fitted separately inside each domain on measured ΔG_add = ΔG_wt + ΔΔG_A + ΔΔG_B (r = δΔΔG - E_d[δΔΔG | ΔG_add]) and on each model's own predicted singles sum ΣΔΔG' = ΔΔG'_A + ΔΔG'_B (r' = δΔΔG' - E_d[δΔΔG' | ΣΔΔG']). Because ΔG_wt is constant within each domain, both smoothers condition on identically ordered additive expectations, removing global floor saturation, per-domain floor offsets, and domain-specific curvature simultaneously while collapsing the trivial -ΔG_add floor control identically to 0.000; n = 12,455 doubles across {nd} domains, unlinked latent scale, B = {B_val:,}; vertical black ticks: ΔG_add > 0 subset. Right: residual formulas and remaining 32.2% non-floor variance.\n"
        ),
        'figure2_panel_f.txt': (
            "Figure 2, Panel f — Intermediate step: Site-pair centering (not benchmarked)\n"
            "============================================================================\n\n"
            "Intermediate residualization card between floor correction (e) and partner isolation (g): floor-corrected residuals (r, r') are grouped into mutated site-pair matrices (i, j), each site pair's scalar mean m_ij is subtracted to produce zero-mean site-pair-centered matrices (r_c = r - m_ij, and analogously for r'). This intermediate step removes constant site-pair offsets accounting for 9.4% of total epistasis variance (right) without separate model benchmarking.\n"
        ),
        'figure2_panel_g.txt': (
            "Figure 2, Panel g — Level 3: Partner-identity epistasis decomposition and benchmark\n"
            "===================================================================================\n\n"
            f"Left: schematic of extracting average partner-identity offsets over mutant rows and columns as centered marginal row and column mean shifts on site-pair-centered matrices from panel f. Middle: mean per-domain Spearman's rho across site-pair-centered partner-identity row and column main-effect offsets (>= 3 measured doubles per row/column inside site-pair matrices >= 20 doubles; B = {B_val:,}; vertical black ticks: ΔG_add > 0 subset) computed on per-domain floor-corrected residuals (r, r'). Right: centered row/column mean-shift summary and 15.5% nested 2-way OLS total variance share.\n"
        ),
        'figure2_panel_h.txt': (
            "Figure 2, Panel h — Level 4: Mutant-pair interaction epistasis decomposition and benchmark (finest; noisy)\n"
            "==========================================================================================================\n\n"
            f"Left: schematic of double-centering site-pair matrices (row and column means = 0) and evaluating specific mutant-pair interaction cells per domain. Middle: mean per-domain Spearman's rho across all NaN-aware double-centered mutant-pair-specific cells within each domain (>= 3 doubles per row and column; unlinked latent scale, B = {B_val:,}; vertical black ticks: ΔG_add > 0 subset; see Supplementary Fig. S27 (fig:si_epistasis_cross_vs_within) for within-model epistasis) comparing UNSMOOTHED predicted epistasis d' = δΔΔG' against per-domain floor-corrected measured residuals r = δΔΔG - E_d[δΔΔG | ΔG_add]. Double-centering already annihilates linear additive trends identically while avoiding smoother curvature leakage into 3x3+ contact blocks. Right: input specification and remaining 7.3% total variance share (purple-to-white gradient bordered in light grey highlights uncertainty over the 3.4-5.1% estimated experimental assay noise [46-69% of this slice], bounded by trypsin/chymotrypsin split-half reliability and sigma = 0.20 kcal/mol combined-protease replicate error).\n"
        ),
    }
    for fname, txt in panel_notes.items():
        atomic_write_text(ann_dir / fname, txt)
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Build Main-Text Figure 2 (epistasis cycles split, floor saturation, additive dG types, domain-grouped 4+1 residual hierarchy).')
    ap.add_argument('--split', choices=('capped', 'mega'), default='capped')
    ap.add_argument('--B', type=int, default=10_000, help='Minimum bootstrap replicates for hierarchy cache (default: 10000).')
    ap.add_argument('--cycles-scale', type=float, default=4.0, help='Rasterization scale for epistasis_cycles_split.svg (default: 4.0).')
    ap.add_argument('--levels-scale', type=float, default=3.0, help='Rasterization scale for epistasis_levels_unified_4plus1.svg (default: 3.0).')
    args = ap.parse_args(argv)
    out = build_figure2(split=args.split, B=args.B, cycles_scale=args.cycles_scale, levels_scale=args.levels_scale)
    print(f'[main_figures:figure2] Saved {out}.{{png,pdf}}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
