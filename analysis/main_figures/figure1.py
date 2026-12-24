#!/usr/bin/env python3
"""Build Main-Text Figure 1 (`analysis/results/00_main_text_figs/figure1.{png,pdf}`).

Layout:
  - Panel a (full left side): Vertical ESM-MSR architecture schematic (`_assets/esm_msr_vertical.svg`,
    rendered without its standalone label so 'a' is placed consistently in the combined figure).
  - Panel b (top right): Stabilizing vs destabilizing MegaScale test-set Spearman's rho (`spearman_stab_destab.csv`).
  - Panel c (middle right): Rectified NDCG@96, singles vs doubles (`ndcg96_singles_doubles.csv`).
  - Panel d (bottom right): Additive vs epistatic double-mutant Spearman's rho (`spearman_doubles_additive_vs_epistatic.csv`)
    with paired one-sided bootstrap p-value brackets (`epistatic_vs_additive_pvalues.csv`).

Usage:
    PYTHONPATH=src:analysis python -m analysis.main_figures.figure1
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import ci
from msr_analysis.paths import REPO_ROOT, atomic_to_csv, atomic_write_text, csv_meets_min_B, results_dir
from msr_analysis.stats import bonferroni, boot_domain_seeds, boot_pvalue, fmt_p, holm, make_domain_seed_draws
from pipelines._tsu_common import (
    BEST_LABEL,
    K_NDCG,
    MIN_N,
    best_other,
    boot_reps,
    count_text,
    diff_df,
    fig_width,
    key_for,
    load_tsu_test_frame,
    main_columns,
    make_domain_counts,
    ndcg96_rectified,
    pair_columns,
    per_library,
    rho_fn,
    table_grouped,
)


def _load_schematic_module():
    mod_path = REPO_ROOT / '_assets' / 'generate_esm_msr_schematics.py'
    spec = importlib.util.spec_from_file_location('_esm_msr_schematics', mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Could not load schematic generator from {mod_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _render_vertical_schematic_image(scale: float = 4.0) -> np.ndarray:
    """Render `_assets/esm_msr_vertical.svg` (no standalone 'a' label) to a high-DPI RGB array."""
    mod = _load_schematic_module()
    svg_str = mod.build_vertical_svg(include_label=False)
    with tempfile.TemporaryDirectory(prefix='esm_msr_fig1_') as tmpdir:
        tmp = Path(tmpdir)
        svg_path = tmp / 'esm_msr_vertical.svg'
        png_path = tmp / 'esm_msr_vertical.png'
        svg_path.write_text(svg_str, encoding='utf-8')
        mod.render_svg_to_png(svg_path, png_path, scale=scale)
        with Image.open(png_path) as im:
            return np.asarray(im.convert('RGB'))


def _p_to_stars(p: float) -> str:
    """Format a one-sided p-value into standard significance asterisks matching Figure 3c."""
    if p is None or not np.isfinite(p):
        return ''
    if p < 1e-4:
        return '****'
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def _fmt_piut(p: float) -> str:
    if not np.isfinite(p):
        return ''
    if p <= 1.5e-4:
        return '<10^{-4}'
    if p < 0.01:
        return f'={p:.4f}'
    return f'={p:.3f}'


def _load_iut_p(pval_csv_name: str, subset_metric: str) -> float:
    p_csv = results_dir('main_text_figs', create=False) / 'pvalues' / pval_csv_name
    if not p_csv.exists():
        return np.nan
    df_p = pd.read_csv(p_csv)
    sub = df_p[(df_p['subset_or_metric'] == subset_metric) & (df_p['test_type'] == 'iut_beats_all_clean')]
    return float(sub['p_one_sided_uncorrected'].iloc[0]) if len(sub) else np.nan


def _load_or_compute_overall_pvalues(
    fr,
    cols: list[dict],
    name_map: dict[str, str],
    *,
    split: str,
    pval_csv_name: str,
    subset_metric: str,
    metric_fn,
    min_n: int,
    B: int = 10_000,
    seed: int = 301,
) -> dict[str, float]:
    """Return ``{display_model_name: p_one_sided_holm}`` testing H1: ESM-MSR > comparator on overall."""
    if split == 'capped':
        p_csv = results_dir('main_text_figs', create=False) / 'pvalues' / pval_csv_name
        if p_csv.exists():
            df_p = pd.read_csv(p_csv)
            sub = df_p[(df_p['subset_or_metric'] == subset_metric) & (df_p['test_type'] == 'pairwise')]
            if len(sub):
                p_col = 'p_one_sided_holm' if 'p_one_sided_holm' in sub.columns else 'p_one_sided_uncorrected'
                out: dict[str, float] = {}
                for row in sub.itertuples(index=False):
                    comp = str(row.comparator)
                    p_val = float(getattr(row, p_col))
                    out[comp] = p_val
                    if comp == 'MutateEverything':
                        out['Mutate Everything'] = p_val
                    elif comp == 'Mutate Everything':
                        out['MutateEverything'] = p_val
                return out

    # Fallback on-the-fly computation (e.g. mega split or missing CSV)
    drawn = [c for c in cols if c.get('draw', True)]
    use = fr.spine['use'].to_numpy()
    vmap: dict[str, pd.DataFrame] = {}
    for c in drawn:
        k = key_for(c, 'all')
        if k is None or k not in fr.preds:
            continue
        disp = name_map.get(c['name'], c['name'])
        vmap[disp] = per_library(fr, k, use, metric_fn, min_n)
    if 'ESM-MSR' not in vmap or len(vmap) < 2:
        return {}
    common_d = sorted(set.intersection(*(set(v.index) for v in vmap.values())))
    d_cnt, _ = make_domain_seed_draws(len(common_d), B=B, seed=seed, seed_counts=(3,))
    rep_map: dict[str, np.ndarray] = {}
    for m, df_v in vmap.items():
        arr = df_v.reindex(common_d).to_numpy(float)
        _, rep_map[m] = boot_domain_seeds(arr, B=B, seed=seed, counts=d_cnt, family=m)
    comps = [m for m in vmap if m != 'ESM-MSR']
    raw_ps = []
    for m in comps:
        fin = (rep_map['ESM-MSR'] - rep_map[m])
        fin = fin[np.isfinite(fin)]
        raw_ps.append(float((int(np.sum(fin <= 0.0)) + 1) / (len(fin) + 1)) if len(fin) else np.nan)
    adj_ps = holm(raw_ps)
    return {m: float(p) for m, p in zip(comps, adj_ps) if np.isfinite(p)}


def _overall_star_ticklabels(
    cols: list[dict],
    p_map: dict[str, float],
    name_map: dict[str, str],
) -> list[str]:
    """Build per-column x-tick labels showing '-' for ESM-MSR and asterisk p-value tiers for comparators."""
    drawn = [c for c in cols if c.get('draw', True)]
    labels: list[str] = []
    for c in drawn:
        disp = name_map.get(c['name'], c['name'])
        if disp == 'ESM-MSR':
            labels.append('-')
        else:
            labels.append(_p_to_stars(p_map.get(disp, np.nan)))
    return labels


def _draw_pair_brackets(
    ax,
    cols: list[dict],
    T: pd.DataFrame,
    p_series: pd.Series,
    subsets: tuple[str, str] = ('additive', 'epistatic'),
    p_name_map: dict[str, str] | None = None,
    B_p: int | None = None,
    score_annotated: bool = True,
    use_stars: bool = False,
) -> float:
    nm = p_name_map or {}
    drawn = [c for c in cols if c.get('draw', True)]
    xs, _ = style.layout_grouped_columns(drawn, gap=0.7)
    top = 0.0
    prev_y = -1e9
    prev_cat = None
    y_pad = 0.23 if score_annotated else 0.035
    min_sep = 0.0 if (use_stars and not score_annotated) else (0.11 if score_annotated else 0.085)
    step_up = 0.0 if (use_stars and not score_annotated) else (0.115 if score_annotated else 0.095)
    for c, x in zip(drawn, xs):
        if c.get('cat') != prev_cat:
            prev_y = -1e9
            prev_cat = c.get('cat')
        r = [T[(T['column'] == c['name']) & (T['subset'] == sub)] for sub in subsets]
        name = nm.get(c['name'], c['name'])
        if name not in p_series.index or not all(len(q) for q in r):
            continue
        hi = max(float(q.iloc[0]['hi']) for q in r)
        y = hi + y_pad
        if min_sep > 0 and abs(y - prev_y) < min_sep:
            y = max(y, prev_y) + step_up
        prev_y = y
        x0, x1 = x - 0.16, x + 0.16
        h = 0.015
        ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color='#333333', lw=1.0, solid_capstyle='butt', clip_on=False, zorder=9)
        if use_stars:
            p_txt = _p_to_stars(float(p_series[name]))
            fs = 20.0 if not score_annotated else 15.0
        else:
            p_txt = fmt_p(float(p_series[name]), B=B_p, prefix='p=').replace('< 1.0e-04', '<1e-4').replace('<1.0e-04', '<1e-4').replace('p=<', 'p<')
            fs = 18.6 if not score_annotated else 15.0
        t_p = ax.text(
            (x0 + x1) / 2, y + 0.012, p_txt,
            ha='center', va='bottom', fontsize=fs, color='#333333', zorder=9,
        )
        if score_annotated:
            t_p._skip_min_text_floor = True
        top = max(top, y + 0.15)
    return top


def build_figure1(
    *,
    split: str = 'capped',
    B: int = 10_000,
    t1: pd.DataFrame | None = None,
    t2: pd.DataFrame | None = None,
    t3: pd.DataFrame | None = None,
    p_spearman_ser: pd.Series | None = None,
    B_p: int | None = None,
    schematic_scale: float = 4.0,
) -> Path:
    """Build and save Main-Text Figure 1 (`00_main_text_figs/figure1.{png,pdf}`)."""
    fr, _ = load_tsu_test_frame(split=split)
    best, _ = best_other(fr)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}
    cols2 = main_columns(fr, best)
    cols3 = pair_columns(fr, best)
    # Single unified bottom-row model labels (shown once under Panel d)
    _lbl_d = {
        'ProSST': 'ProSST\n(WT- → Dual-view)',
        'ProteinMPNN': 'ProteinMPNN\n(One- → Two-shot)',
        'ESM3-small-open': 'ESM3-small-open\n(Additive → Direct)',
        'ESM-MSR': 'ESM-MSR\n(WT- → Dual-view)',
        'MutateEverything': 'Mutate Everything\n(Stg. 1 → 2)',
        'ThermoMPNN': 'ThermoMPNN\n(Single → -D)',
        'SPURS': 'SPURS\n(Single → -multi)',
        'GeoDDG-3D': 'GeoDDG-3D\n(Singles → double)',
        'best other ddG': 'GeoDDG-3D\n(Singles → double)',
        'Rosetta': 'Rosetta\n(Singles → double)',
    }
    cols3 = [dict(c, label=_lbl_d.get(c['name'], c['label'])) for c in cols3]

    mega_dir = results_dir('megascale', split=split, create=False)
    epi_dir = results_dir('epistasis', split=split, create=False)

    f1_csv = mega_dir / 'ndcg96_singles_doubles.csv'
    f2_csv = mega_dir / 'spearman_stab_destab.csv'
    f3_csv = epi_dir / 'spearman_doubles_additive_vs_epistatic.csv'
    need_t1 = t1 is None and not csv_meets_min_B(f1_csv, B)
    need_t2 = t2 is None and not csv_meets_min_B(f2_csv, B)
    need_t3 = t3 is None and not csv_meets_min_B(f3_csv, B)
    if need_t1 or need_t2 or need_t3:
        from pipelines.p02_tsuboyama import add_esm3_marginal_additive

        stale = [nm for nm, flag in ((f1_csv.name, need_t1), (f2_csv.name, need_t2), (f3_csv.name, need_t3)) if flag]
        print(f'[main_figures:figure1] Refreshing {", ".join(stale)} at B={B:,} (missing or B < {B:,})')
        fr_r, _ = load_tsu_test_frame(split=split)
        add_esm3_marginal_additive(fr_r, split=split)
        sp_r = fr_r.spine
        use_r = sp_r['use'].to_numpy()
        n_mut_r = sp_r['n_mut'].to_numpy()
        single_r, double_r = use_r & (n_mut_r == 1), use_r & (n_mut_r == 2)
        y_r = sp_r['y'].to_numpy()
        libs_r = sorted(np.unique(sp_r['group'].to_numpy()[use_r]))
        counts_r = make_domain_counts(libs_r, B=B, seed=5)
        best_r, _ = best_other(fr_r)
        cols2_r = main_columns(fr_r, best_r)
        cols3_r = pair_columns(fr_r, best_r)
        if need_t1:
            t1 = pd.concat([
                table_grouped(fr_r, cols2_r, {'singles': (single_r, 'singles'), 'doubles': (double_r, 'doubles')}, ndcg96_rectified, 1, counts_r, libs_r),
                table_grouped(fr_r, cols2_r, {'overall': (use_r, 'all')}, ndcg96_rectified, 1, counts_r, libs_r),
            ], ignore_index=True)
            atomic_to_csv(t1, results_dir('megascale', split=split) / f1_csv.name, index=False, float_format='%.4f')
        if need_t2:
            t2 = pd.concat([
                table_grouped(fr_r, cols2_r, {'stabilizing': (use_r & (y_r > 0), 'all'), 'destabilizing': (use_r & (y_r < 0), 'all')}, rho_fn, MIN_N, counts_r, libs_r, kind='domain'),
                table_grouped(fr_r, cols2_r, {'overall': (use_r, 'all')}, rho_fn, 3, counts_r, libs_r, kind='domain'),
            ], ignore_index=True)
            atomic_to_csv(t2, results_dir('megascale', split=split) / f2_csv.name, index=False, float_format='%.4f')
        if need_t3:
            t3 = table_grouped(fr_r, cols3_r, {'additive': (double_r, 'singles'), 'epistatic': (double_r, 'doubles')}, rho_fn, MIN_N, counts_r, libs_r)
            atomic_to_csv(t3, results_dir('epistasis', split=split) / f3_csv.name, index=False, float_format='%.4f')

    if t1 is None:
        t1 = pd.read_csv(f1_csv)
    if t2 is None:
        t2 = pd.read_csv(f2_csv)
    if t3 is None:
        t3 = pd.read_csv(f3_csv)
    if p_spearman_ser is None:
        # Prefer Holm-adjusted within-model p-values from main figure1d p-value table (B = 10,000)
        p1d_csv = results_dir('main_text_figs', create=False) / 'pvalues' / 'figure1d_doubles_add_vs_epi_pvalues.csv'
        if split == 'capped' and p1d_csv.exists():
            p1d_df = pd.read_csv(p1d_csv)
            sub_w = p1d_df[p1d_df['test_type'] == 'within_model_epistatic_vs_additive'].copy()
            if len(sub_w):
                sub_w['model'] = sub_w['msr_model'].astype(str).str.replace(r'\s*\(epistatic\)$', '', regex=True)
                p_col = 'p_one_sided_holm' if 'p_one_sided_holm' in sub_w.columns else 'p_one_sided_uncorrected'
                p_spearman_ser = sub_w.set_index('model')[p_col]
                if B_p is None and 'B' in sub_w.columns:
                    B_p = int(sub_w['B'].iloc[0])
        if p_spearman_ser is None:
            p_csv = epi_dir / 'epistatic_vs_additive_pvalues.csv'
            if p_csv.exists():
                p_df = pd.read_csv(p_csv)
                p_spearman_ser = pd.Series(holm(p_df['p_one'].to_numpy(float)), index=p_df['model'])
                if B_p is None and 'B' in p_df.columns and len(p_df):
                    B_p = int(p_df['B'].iloc[0])

    B_ov = B_p or 10_000
    p_ov_b = _load_or_compute_overall_pvalues(
        fr, cols2, name_map,
        split=split,
        pval_csv_name='figure1b_megascale_stab_destab_pvalues.csv',
        subset_metric='per_domain_mean_spearman_overall',
        metric_fn=rho_fn,
        min_n=3,
        B=B_ov,
        seed=301,
    )
    p_ov_c = _load_or_compute_overall_pvalues(
        fr, cols2, name_map,
        split=split,
        pval_csv_name='figure1c_ndcg96_singles_doubles_pvalues.csv',
        subset_metric='rectified_NDCG96_overall',
        metric_fn=ndcg96_rectified,
        min_n=1,
        B=B_ov,
        seed=520,
    )

    T1_nd = t1[t1['subset'] != 'overall']
    ov1_nd = t1[t1['subset'] == 'overall']
    d1_diff = (ov1_nd.set_index('column')['value'] - T1_nd[T1_nd['subset'] == 'singles'].set_index('column')['value']).dropna()
    d1_diff = d1_diff[[c['name'] for c in cols2 if c.get('draw', True) and c['name'] in d1_diff.index]]
    draw_ov1 = int((d1_diff.abs() <= 0.01).sum()) < 0.9 * len(d1_diff)

    T2_st = t2[t2['subset'] != 'overall']
    ov2_st = t2[t2['subset'] == 'overall']

    # Render vertical architecture schematic without its standalone 'a' label
    img_a = _render_vertical_schematic_image(scale=schematic_scale)

    fig = plt.figure(figsize=(24.0, 17.2), facecolor='white')

    # Left panel (a): full-height vertical architecture schematic (1020 x 1340) sized so every SVG text is >= 5.0 pt at 180 mm
    gs_left = fig.add_gridspec(1, 1, left=0.006, right=0.510, top=0.988, bottom=0.012)
    ax_a = fig.add_subplot(gs_left[0, 0])
    ax_a.imshow(img_a, interpolation='lanczos')
    ax_a.set_axis_off()

    # Right panels stacked vertically with generous horizontal gutter from Panel a and airy inter-panel gaps:
    #   b (top): Stabilizing vs destabilizing Spearman's rho (x-ticks: overall ESM-MSR superiority asterisks)
    #   c (middle): Rectified NDCG@96, singles vs doubles (x-ticks: overall ESM-MSR superiority asterisks)
    #   d (bottom): Additive vs epistatic double-mutant Spearman's rho (x-ticks: model names & readouts)
    # Explicit Nature-standard canvas font sizes (24.0 in canvas -> scale ~0.295x at 180 mm):
    #   panel letters 27.6 pt (~8.1 pt), axis/cat headers 19.6-23.0 pt (~5.8-6.8 pt),
    #   ticks/legends/p-values 17.4-20.0 pt (~5.1-5.9 pt).
    rx0, rx1 = 0.580, 0.994
    ax_b = fig.add_axes([rx0, 0.718, rx1 - rx0, 0.214])
    ax_c = fig.add_axes([rx0, 0.432, rx1 - rx0, 0.214])
    ax_d = fig.add_axes([rx0, 0.146, rx1 - rx0, 0.214])

    fig1_cats = {
        'zeroshot': 'Zero-shot',
        'transfer': 'Retrained on Homology-\nRestricted MegaScale',
        'supervised': 'Supervised,\nnot MegaScale',
    }
    n_stab = int(T2_st[T2_st['subset'] == 'stabilizing']['n_variants'].max())
    n_dest = int(T2_st[T2_st['subset'] == 'destabilizing']['n_variants'].max())
    n_sng = int(T1_nd[T1_nd['subset'] == 'singles']['n_variants'].max())
    n_dbl = int(T1_nd[T1_nd['subset'] == 'doubles']['n_variants'].max())
    n_dbl3 = int(t3['n_variants'].max())
    xs_b, _ = style.bar_panel(
        ax_b, cols2, T2_st, ('stabilizing', 'destabilizing'),
        (f'stab., ΔΔG>0 (n={n_stab:,})', f'destab., ΔΔG<0 (n={n_dest:,})'),
        "Spearman's ρ\n(mean over test domains)", (-0.10, 1.26),
        overall_df=ov2_st, overall_label=f'overall (n={int(ov2_st.n_variants.max()):,})',
        headers=True, annotate=False, zero_line=True, tick_fs=20.0, cats=fig1_cats,
    )
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    # Center x-ticks between the two bars: style.bar_panel uses offsets (-0.27, +0.05) -> midpoint -0.11 when overall_df is drawn
    ax_b.set_xticks([x - 0.11 for x in xs_b])
    ax_b.set_xticklabels(
        _overall_star_ticklabels(cols2, p_ov_b, name_map),
        rotation=0, ha='center', rotation_mode='default', fontsize=20.0,
    )
    if ax_b.get_legend() is not None:
        leg_b = ax_b.get_legend()
        ax_b.legend(handles=list(leg_b.legend_handles), labels=[t.get_text() for t in leg_b.get_texts()], ncol=2, loc='upper left', fontsize=17.1, framealpha=0.92, borderpad=0.18, columnspacing=0.35, handlelength=0.95, handletextpad=0.25)
    if split == 'capped':
        p_iut_b = _load_iut_p('figure1b_megascale_stab_destab_pvalues.csv', 'per_domain_mean_spearman_overall')
        if np.isfinite(p_iut_b):
            ax_b.text(
                0.994, 0.96, rf'overall $p_{{\mathrm{{IUT}}}}{_fmt_piut(p_iut_b)}$',
                transform=ax_b.transAxes, ha='right', va='top', fontsize=17.2, fontweight='semibold',
                color='#222222', zorder=10,
            )

    xs_c, _ = style.bar_panel(
        ax_c, cols2, T1_nd, ('singles', 'doubles'),
        (f'singles (n={n_sng:,})', f'doubles (n={n_dbl:,})'),
        f'Rectified NDCG@{K_NDCG}\n(mean over test domains)', (0.0, 1.18),
        overall_df=ov1_nd if draw_ov1 else None,
        overall_label=f'overall (n={int(ov1_nd.n_variants.max()):,})',
        headers=False, annotate=False, tick_fs=20.0,
    )
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    c_bar_mid = -0.11 if draw_ov1 else 0.0
    ax_c.set_xticks([x + c_bar_mid for x in xs_c])
    ax_c.set_xticklabels(
        _overall_star_ticklabels(cols2, p_ov_c, name_map),
        rotation=0, ha='center', rotation_mode='default', fontsize=20.0,
    )
    if ax_c.get_legend() is not None:
        leg_c = ax_c.get_legend()
        ax_c.legend(handles=list(leg_c.legend_handles), labels=[t.get_text() for t in leg_c.get_texts()], ncol=2, loc='upper left', fontsize=18.2, framealpha=0.92, borderpad=0.25, columnspacing=0.65, handlelength=1.2)
    if split == 'capped':
        p_iut_c = _load_iut_p('figure1c_ndcg96_singles_doubles_pvalues.csv', 'rectified_NDCG96_overall')
        if np.isfinite(p_iut_c):
            ax_c.text(
                0.992, 0.96, rf'overall $p_{{\mathrm{{IUT}}}}{_fmt_piut(p_iut_c)}$',
                transform=ax_c.transAxes, ha='right', va='top', fontsize=18.2, fontweight='semibold',
                color='#222222', zorder=10,
            )

    style.bar_panel(
        ax_d, cols3, t3, ('additive', 'epistatic'),
        (f'additive (n={n_dbl3:,})', f'epistatic (n={n_dbl3:,})'),
        "Spearman's ρ,\ndouble mutants", (0.0, 1.28),
        headers=False, annotate=False, tick_fs=19.6,
    )
    ax_d.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    if p_spearman_ser is not None:
        top_y = _draw_pair_brackets(ax_d, cols3, t3, p_spearman_ser, p_name_map=name_map, B_p=B_p, score_annotated=False, use_stars=True)
        if top_y > 1.28:
            ax_d.set_ylim(0.0, top_y + 0.05)
    if ax_d.get_legend() is not None:
        leg_d = ax_d.get_legend()
        ax_d.legend(handles=list(leg_d.legend_handles), labels=[t.get_text() for t in leg_d.get_texts()], ncol=2, loc='upper left', fontsize=17.2, framealpha=0.92, borderpad=0.20, columnspacing=0.45, handlelength=1.0, handletextpad=0.28)
    if split == 'capped':
        p_iut_d = _load_iut_p('figure1d_doubles_add_vs_epi_pvalues.csv', 'per_domain_mean_spearman_epistatic')
        if np.isfinite(p_iut_d):
            ax_d.text(
                0.994, 0.96, rf'epistatic $p_{{\mathrm{{IUT}}}}{_fmt_piut(p_iut_d)}$',
                transform=ax_d.transAxes, ha='right', va='top', fontsize=17.2, fontweight='semibold',
                color='#222222', zorder=10,
            )

    for ax_s in (ax_b, ax_c, ax_d):
        ax_s.yaxis.label.set_fontsize(23.0)
        ax_s.tick_params(axis='y', labelsize=20.0)
    for txt in ax_b.texts:
        txt.set_fontsize(19.6)
    for lbl in ax_d.get_xticklabels():
        lbl.set_rotation(45)
        lbl.set_ha('right')
        lbl.set_rotation_mode('anchor')
        lbl.set_linespacing(0.88)

    # Nature-style bold lowercase sans-serif sub-figure annotations: a (left), b/c/d (right stack)
    fig.canvas.draw()
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    pc = ax_c.get_position()
    pd_ = ax_d.get_position()
    y_top_lbl = max(pa.y1, pb.y1 + 0.054)
    fig.text(0.008, y_top_lbl, 'a', ha='left', va='top', fontsize=28.8, fontweight='bold')
    fig.text(pb.x0 - 0.068, y_top_lbl, 'b', ha='left', va='top', fontsize=28.8, fontweight='bold')
    fig.text(pc.x0 - 0.068, pc.y1 + 0.022, 'c', ha='left', va='top', fontsize=28.8, fontweight='bold')
    fig.text(pd_.x0 - 0.068, pd_.y1 + 0.022, 'd', ha='left', va='top', fontsize=28.8, fontweight='bold')

    out_path = results_dir('main_text_figs') / 'figure1'
    style.save(fig, out_path)
    return out_path


def _pearson_fn(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import pearsonr
    return float(pearsonr(p, y)[0]) if len(y) >= 3 and np.ptp(p) > 0 and np.ptp(y) > 0 else np.nan


def _rmse_fn(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2))) if len(y) >= 1 else np.nan


def _enrich_summary_table(fr, T: pd.DataFrame, cells: dict, min_n_map: dict[str, int], name_map: dict[str, str]) -> pd.DataFrame:
    """Add mean per-domain Pearson's r and RMSE (kcal/mol) alongside Spearman's rho and sample sizes."""
    out = T.copy()
    r_vals, rmse_vals = [], []
    for row in out.itertuples(index=False):
        m_sub = cells[row.subset][0]
        mn = min_n_map[row.subset]
        df_r = per_library(fr, row.key, m_sub, _pearson_fn, mn)
        df_e = per_library(fr, row.key, m_sub, _rmse_fn, mn)
        r_vals.append(float(df_r.mean(axis=1).mean()) if len(df_r) else np.nan)
        rmse_vals.append(float(df_e.mean(axis=1).mean()) if len(df_e) else np.nan)
    out['model'] = out['column'].map(lambda x: name_map.get(x, x))
    out['pearson_r'] = r_vals
    out['rmse'] = rmse_vals
    return out


def _compute_epi_vs_add_pvalues(fr, cols_pair: list[dict], double_mask: np.ndarray, B: int = 10_000) -> pd.DataFrame:
    """Paired one-sided domain x seed bootstrap test for H1: epistatic > additive Spearman rho on doubles."""
    name_map = {c['name']: c['name'] for c in cols_pair}
    rows = []
    # Collect per-domain tables for models with distinct additive & epistatic keys
    valid = []
    for c in cols_pair:
        ka, ke = c.get('single'), c.get('double')
        if not ka or not ke or ka == ke or ka not in fr.preds or ke not in fr.preds:
            continue
        va = per_library(fr, ka, double_mask, rho_fn, MIN_N)
        ve = per_library(fr, ke, double_mask, rho_fn, MIN_N)
        common = sorted(set(va.index) & set(ve.index))
        if len(common) < 2:
            continue
        valid.append((c['name'], ka, ke, va.reindex(common), ve.reindex(common), common))
    if not valid:
        return pd.DataFrame()
    all_libs = sorted(set().union(*(set(x[5]) for x in valid)))
    counts = make_domain_counts(all_libs, B=B, seed=29)
    for m_name, ka, ke, va, ve, common in valid:
        ra = boot_reps(va, all_libs, counts)
        re_ = boot_reps(ve, all_libs, counts)
        d_reps = re_ - ra
        pt_a = float(va.mean(axis=1).mean())
        pt_e = float(ve.mean(axis=1).mean())
        delta = pt_e - pt_a
        lo, hi = ci(d_reps)
        p_one = boot_pvalue(d_reps, null=0.0, alternative='greater')
        p_two = boot_pvalue(d_reps, null=0.0, alternative='two-sided')
        dom_higher = int((ve.mean(axis=1) > va.mean(axis=1)).sum())
        rows.append(dict(
            model=name_map[m_name],
            additive=ka,
            epistatic=ke,
            rho_additive=pt_a,
            rho_epistatic=pt_e,
            delta=delta,
            lo=lo,
            hi=hi,
            domains_higher=dom_higher,
            n_domains=len(common),
            p_one=p_one,
            p_two=p_two,
            B=B,
        ))
    res = pd.DataFrame(rows)
    if len(res):
        res['p_one_holm'] = holm(res['p_one'].to_numpy(float))
        res['p_one_bonf'] = bonferroni(res['p_one'].to_numpy(float))
    return res


def build_supp_mega_splits_figure1(*, B: int = 10_000, refresh: bool = True) -> Path:
    """Build Supplementary Figure 1 reproduction on Canonical MegaScale (`mega_splits`), 3 stacked panels (a: stab/destab, b: rectified NDCG@96, c: doubles add vs epi)."""
    from msr_analysis import data as D

    if refresh:
        D.load_frame('tsuboyama_mega_test', refresh=True)
    fr, _ = load_tsu_test_frame(split='mega')
    sp = fr.spine
    use = sp['use'].to_numpy()
    y = sp['y'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy()
    single = use & (n_mut == 1)
    double = use & (n_mut == 2)
    libs = sorted(np.unique(sp['group'].to_numpy()[use]))
    counts = make_domain_counts(libs, B=B, seed=5)

    best, _ = best_other(fr)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}
    cols_a = main_columns(fr, best)
    cols_b = pair_columns(fr, best)
    drawn_a = [c for c in cols_a if c.get('draw', True)]
    drawn_b = [c for c in cols_b if c.get('draw', True)]

    cells_a = {'stabilizing': (use & (y > 0), 'all'), 'destabilizing': (use & (y < 0), 'all')}
    t_a_st = table_grouped(fr, drawn_a, cells_a, rho_fn, MIN_N, counts, libs)
    ov_a_st = table_grouped(fr, drawn_a, {'overall': (use, 'all')}, rho_fn, 3, counts, libs)
    t_a_all = pd.concat([t_a_st, ov_a_st], ignore_index=True)

    cells_nd = {'singles': (single, 'singles'), 'doubles': (double, 'doubles')}
    t_nd_sd = table_grouped(fr, drawn_a, cells_nd, ndcg96_rectified, 1, counts, libs)
    ov_nd_sd = table_grouped(fr, drawn_a, {'overall': (use, 'all')}, ndcg96_rectified, 1, counts, libs)
    t_nd_all = pd.concat([t_nd_sd, ov_nd_sd], ignore_index=True)
    d_nd = (ov_nd_sd.set_index('column')['value'] - t_nd_sd[t_nd_sd['subset'] == 'singles'].set_index('column')['value']).dropna()
    d_nd = d_nd[[c['name'] for c in drawn_a if c['name'] in d_nd.index]]
    draw_ov_nd = int((d_nd.abs() <= 0.01).sum()) < 0.9 * len(d_nd)

    cells_b = {'additive': (double, 'singles'), 'epistatic': (double, 'doubles')}
    t_b = table_grouped(fr, drawn_b, cells_b, rho_fn, MIN_N, counts, libs)
    p_epi_df = _compute_epi_vs_add_pvalues(fr, drawn_b, double, B=B)
    p_epi_ser = p_epi_df.set_index('model')['p_one_holm'] if len(p_epi_df) else pd.Series(dtype=float)

    # Match Main-Text Figure 1: Holm significance stars under a & b, Holm asterisks on c brackets, p_IUT top-right
    p_ov_a = _load_or_compute_overall_pvalues(
        fr, drawn_a, name_map,
        split='mega',
        pval_csv_name='_mega_splits_fig1a_stab_destab_pvalues.csv',
        subset_metric='per_domain_mean_spearman_overall',
        metric_fn=rho_fn,
        min_n=3,
        B=B,
        seed=301,
    )
    p_ov_nd = _load_or_compute_overall_pvalues(
        fr, drawn_a, name_map,
        split='mega',
        pval_csv_name='_mega_splits_fig1b_ndcg96_pvalues.csv',
        subset_metric='rectified_NDCG96_overall',
        metric_fn=ndcg96_rectified,
        min_n=1,
        B=B,
        seed=520,
    )
    # Epistatic p_IUT for Panel c (matching seed=401 in _mega_splits_fig1b_doubles_pvalues.csv)
    _epi_vmap = {}
    for c in drawn_b:
        k = key_for(c, 'doubles')
        if k is not None and k in fr.preds:
            _epi_vmap[name_map.get(c['name'], c['name'])] = per_library(fr, k, double, rho_fn, MIN_N)
    p_iut_epi = np.nan
    if 'ESM-MSR' in _epi_vmap and len(_epi_vmap) >= 2:
        _c_doms = sorted(set.intersection(*(set(v.index) for v in _epi_vmap.values())))
        _dc_e, _ = make_domain_seed_draws(len(_c_doms), B=B, seed=401, seed_counts=(3,))
        _rm_e = {m: boot_domain_seeds(v.reindex(_c_doms).to_numpy(float), B=B, seed=401, counts=_dc_e, family=m)[1] for m, v in _epi_vmap.items()}
        _epi_raw_ps = []
        for m in _rm_e:
            if m != 'ESM-MSR':
                _d = _rm_e['ESM-MSR'] - _rm_e[m]
                _d = _d[np.isfinite(_d)]
                if len(_d):
                    _epi_raw_ps.append(float((int(np.sum(_d <= 0.0)) + 1) / (len(_d) + 1)))
        if _epi_raw_ps:
            p_iut_epi = float(max(_epi_raw_ps))
    p_iut_a = float(max(p_ov_a.values())) if p_ov_a else np.nan
    p_iut_nd = float(max(p_ov_nd.values())) if p_ov_nd else np.nan
    _lbl_c = {
        'ProSST': 'ProSST\n(WT- → Dual-view)',
        'ProteinMPNN': 'ProteinMPNN\n(One- → Two-shot)',
        'ESM3-small-open': 'ESM3-small-open\n(Additive → Direct)',
        'ESM-MSR': 'ESM-MSR\n(WT- → Dual-view)',
        'MutateEverything': 'Mutate Everything\n(Stg. 1 → 2)',
        'ThermoMPNN': 'ThermoMPNN\n(Single → -D)',
        'SPURS': 'SPURS\n(Single → -multi)',
        'GeoDDG-3D': 'GeoDDG-3D\n(Singles → double)',
        'best other ddG': 'GeoDDG-3D\n(Singles → double)',
        'Rosetta': 'Rosetta\n(Singles → double)',
    }
    drawn_b_plot = [dict(c, label=_lbl_c.get(c['name'], c['label'])) for c in drawn_b]

    cats_mega = {
        'zeroshot': 'Zero-shot',
        'transfer': 'Retrained on Canonical\nMegaScale (mega_splits)',
        'supervised': 'Supervised,\nnot MegaScale',
    }
    n_stab = int(t_a_st[t_a_st['subset'] == 'stabilizing']['n_variants'].max())
    n_dest = int(t_a_st[t_a_st['subset'] == 'destabilizing']['n_variants'].max())
    n_sng = int(t_nd_sd[t_nd_sd['subset'] == 'singles']['n_variants'].max())
    n_dbl = int(t_nd_sd[t_nd_sd['subset'] == 'doubles']['n_variants'].max())
    n_dbl3 = int(t_b['n_variants'].max())

    fig = plt.figure(figsize=(13.2, 14.8), facecolor='white')
    rx0, rx1 = 0.112, 0.988
    ax_a = fig.add_axes([rx0, 0.706, rx1 - rx0, 0.228])
    ax_nd = fig.add_axes([rx0, 0.418, rx1 - rx0, 0.228])
    ax_b = fig.add_axes([rx0, 0.130, rx1 - rx0, 0.228])

    xs_a, _ = style.bar_panel(
        ax_a, drawn_a, t_a_st, ('stabilizing', 'destabilizing'),
        (f'stabilizing, ΔΔG>0 (n={n_stab:,})', f'destabilizing, ΔΔG<0 (n={n_dest:,})'),
        "Spearman's ρ\n(mean over test domains)", (-0.12, 1.26),
        overall_df=ov_a_st, overall_label=f'overall (n={int(ov_a_st.n_variants.max()):,})',
        headers=True, annotate=False, zero_line=True, tick_fs=12.5, cats=cats_mega,
    )
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_xticks([x - 0.11 for x in xs_a])
    ax_a.set_xticklabels(
        _overall_star_ticklabels(drawn_a, p_ov_a, name_map),
        rotation=0, ha='center', rotation_mode='default', fontsize=12.5,
    )
    if ax_a.get_legend() is not None:
        leg_a = ax_a.get_legend()
        ax_a.legend(handles=list(leg_a.legend_handles), labels=[t.get_text() for t in leg_a.get_texts()], ncol=2, loc='upper left', fontsize=11.0, framealpha=0.92, borderpad=0.25, columnspacing=0.65, handlelength=1.25)
    if np.isfinite(p_iut_a):
        ax_a.text(
            0.992, 0.96, rf'overall $p_{{\mathrm{{IUT}}}}{_fmt_piut(p_iut_a)}$',
            transform=ax_a.transAxes, ha='right', va='top', fontsize=11.8, fontweight='semibold',
            color='#222222', zorder=10,
        )

    xs_nd, _ = style.bar_panel(
        ax_nd, drawn_a, t_nd_sd, ('singles', 'doubles'),
        (f'singles (n={n_sng:,})', f'doubles (n={n_dbl:,})'),
        f'Rectified NDCG@{K_NDCG}\n(mean over test domains)', (0.0, 1.18),
        overall_df=ov_nd_sd if draw_ov_nd else None,
        overall_label=f'overall (n={int(ov_nd_sd.n_variants.max()):,})',
        headers=False, annotate=False, tick_fs=12.5, cats=cats_mega,
    )
    ax_nd.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    nd_mid = -0.11 if draw_ov_nd else 0.0
    ax_nd.set_xticks([x + nd_mid for x in xs_nd])
    ax_nd.set_xticklabels(
        _overall_star_ticklabels(drawn_a, p_ov_nd, name_map),
        rotation=0, ha='center', rotation_mode='default', fontsize=12.5,
    )
    if ax_nd.get_legend() is not None:
        leg_nd = ax_nd.get_legend()
        ax_nd.legend(handles=list(leg_nd.legend_handles), labels=[t.get_text() for t in leg_nd.get_texts()], ncol=2, loc='upper left', fontsize=11.0, framealpha=0.92, borderpad=0.25, columnspacing=0.65, handlelength=1.25)
    if np.isfinite(p_iut_nd):
        ax_nd.text(
            0.992, 0.96, rf'overall $p_{{\mathrm{{IUT}}}}{_fmt_piut(p_iut_nd)}$',
            transform=ax_nd.transAxes, ha='right', va='top', fontsize=11.8, fontweight='semibold',
            color='#222222', zorder=10,
        )

    style.bar_panel(
        ax_b, drawn_b_plot, t_b, ('additive', 'epistatic'),
        (f'additive (n={n_dbl3:,})', f'epistatic (n={n_dbl3:,})'),
        "Spearman's ρ,\ndouble mutants", (0.0, 1.28),
        headers=False, annotate=False, tick_fs=12.2, cats=cats_mega,
    )
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    if len(p_epi_ser):
        top_y = _draw_pair_brackets(ax_b, drawn_b_plot, t_b, p_epi_ser, p_name_map={}, B_p=B, score_annotated=False, use_stars=True)
        for txt in ax_b.texts:
            txt.set_fontsize(12.5)
        if top_y > 1.28:
            ax_b.set_ylim(0.0, top_y + 0.04)
    if ax_b.get_legend() is not None:
        leg_b = ax_b.get_legend()
        ax_b.legend(handles=list(leg_b.legend_handles), labels=[t.get_text() for t in leg_b.get_texts()], ncol=2, loc='upper left', fontsize=11.0, framealpha=0.92, borderpad=0.25, columnspacing=0.65, handlelength=1.25)
    if np.isfinite(p_iut_epi):
        ax_b.text(
            0.992, 0.96, rf'epistatic $p_{{\mathrm{{IUT}}}}{_fmt_piut(p_iut_epi)}$',
            transform=ax_b.transAxes, ha='right', va='top', fontsize=11.8, fontweight='semibold',
            color='#222222', zorder=10,
        )

    for ax_s in (ax_a, ax_nd, ax_b):
        ax_s.yaxis.label.set_fontsize(14.0)
        ax_s.tick_params(axis='y', labelsize=12.2)
    for txt in ax_a.texts:
        if 'IUT' not in txt.get_text():
            txt.set_fontsize(12.5)
    for lbl in ax_b.get_xticklabels():
        lbl.set_rotation(45)
        lbl.set_ha('right')
        lbl.set_rotation_mode('anchor')
        lbl.set_linespacing(0.88)

    fig.canvas.draw()
    pa = ax_a.get_position()
    pnd = ax_nd.get_position()
    pb = ax_b.get_position()
    fig.text(0.012, pa.y1 + 0.048, 'a', ha='left', va='top', fontsize=18.5, fontweight='bold')
    fig.text(0.012, pnd.y1 + 0.022, 'b', ha='left', va='top', fontsize=18.5, fontweight='bold')
    fig.text(0.012, pb.y1 + 0.022, 'c', ha='left', va='top', fontsize=18.5, fontweight='bold')

    supp_dir = results_dir('supplementary_figs')
    out_path = supp_dir / '_mega_splits_fig1'
    style.save(fig, out_path)

    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_mega_splits_fig1.txt',
        f"""Supplementary Figure — Canonical MegaScale Split (mega_splits) Recreation of Main Figure 1b–d
===============================================================================================

Non-diagrammatic panels of Main Figure 1 (panels b–d; architecture schematic 1a omitted) reproduced on the canonical MegaScale split (`mega_splits`, {len(libs)} test domains, {int(ov_a_st.n_variants.max()):,} uncensored test variants) with all transfer models trained on `mega_splits` train (3 seeds each, averaged; B = {B:,} paired domain-cluster x replicate bootstrap).

a. Mean per-domain Spearman's rho across stabilizing (ddG > 0, n = {n_stab:,}), destabilizing (ddG < 0, n = {n_dest:,}), and overall (horizontal bars, n = {int(ov_a_st.n_variants.max()):,}) test variants. Symbols below bars report Holm-adjusted one-sided paired bootstrap superiority of ESM-MSR over each comparator on overall rho (- = reference, * p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, ns p >= 0.05); top-right reports overall p_IUT.
b. Mean per-domain Rectified NDCG@96 across single mutants (n = {n_sng:,}), double mutants (n = {n_dbl:,}), and overall (horizontal bars). Symbols below bars report Holm-adjusted one-sided paired bootstrap superiority of ESM-MSR on overall Rectified NDCG@96; top-right reports overall p_IUT.
c. Mean per-domain Spearman's rho on double mutants (n = {n_dbl3:,}) comparing additive summed single-mutant predictions (hatched) versus direct epistatic double-mutant predictions (solid), with Holm-adjusted paired one-sided bootstrap significance tiers (* p < 0.05, ** p < 1e-2, *** p < 1e-3, **** p < 1e-4, ns p >= 0.05; H1: epistatic > additive); top-right reports epistatic p_IUT for ESM-MSR vs all 8 comparators.

Data completeness: Complete for all 9 benchmarked models (ProSST, ProteinMPNN, ESM3-small-open, ESM-MSR, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta). ESM3ΔG is omitted on MegaScale as in Main Figure 1 due to homologous overlap with its MGnify training set.
""",
    )

    # Export source data (with Pearson's r, RMSE, and sample sizes) + paired one-sided bootstrap p-value tables
    src_dir = supp_dir / 'source_data'
    pval_dir = supp_dir / 'pvalues'
    src_dir.mkdir(parents=True, exist_ok=True)
    pval_dir.mkdir(parents=True, exist_ok=True)

    cells_a_full = {'stabilizing': (use & (y > 0), 'all'), 'destabilizing': (use & (y < 0), 'all'), 'overall': (use, 'all')}
    min_n_a = {'stabilizing': MIN_N, 'destabilizing': MIN_N, 'overall': 3}
    t_a_enriched = _enrich_summary_table(fr, t_a_all, cells_a_full, min_n_a, name_map)
    t_nd_enriched = _enrich_summary_table(
        fr, t_nd_all,
        {'singles': (single, 'singles'), 'doubles': (double, 'doubles'), 'overall': (use, 'all')},
        {'singles': 1, 'doubles': 1, 'overall': 1},
        name_map,
    )
    t_b_enriched = _enrich_summary_table(fr, t_b, cells_b, {'additive': MIN_N, 'epistatic': MIN_N}, name_map)
    atomic_to_csv(t_a_enriched, src_dir / '_mega_splits_fig1_panel_a_summary_sourcedata.csv', index=False, float_format='%.4f')
    atomic_to_csv(t_nd_enriched, src_dir / '_mega_splits_fig1_ndcg96_summary_sourcedata.csv', index=False, float_format='%.4f')
    atomic_to_csv(t_b_enriched, src_dir / '_mega_splits_fig1_panel_b_summary_sourcedata.csv', index=False, float_format='%.4f')
    if len(p_epi_df):
        p_epi_out = p_epi_df.copy()
        p_epi_out['model'] = p_epi_out['model'].map(lambda x: name_map.get(x, x))
        atomic_to_csv(p_epi_out, src_dir / '_mega_splits_fig1_panel_b_brackets_sourcedata.csv', index=False, float_format='%.6g')

    # Per-domain source data + ESM-MSR vs comparator paired one-sided bootstrap p-values
    def _one_sided_p(diffs: np.ndarray) -> tuple[float, int, int]:
        fin = diffs[np.isfinite(diffs)]
        nf = int(np.sum(fin <= 0.0))
        return float((nf + 1) / (len(fin) + 1)), nf, int(len(fin))

    # Panel a per-domain + p-values
    per_dom_a = []
    vals_a: dict[tuple[str, str], pd.DataFrame] = {}
    r_a: dict[tuple[str, str], float] = {}
    e_a: dict[tuple[str, str], float] = {}
    n_var_a = {}
    for sub_name, (m_sub, which) in cells_a_full.items():
        mn = min_n_a[sub_name]
        n_var_a[sub_name] = int((m_sub & np.isfinite(y)).sum())
        for c in drawn_a:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            df_v = per_library(fr, k, m_sub, rho_fn, mn)
            df_r = per_library(fr, k, m_sub, _pearson_fn, mn)
            df_e = per_library(fr, k, m_sub, _rmse_fn, mn)
            vals_a[(sub_name, disp)] = df_v
            r_a[(sub_name, disp)] = float(df_r.mean(axis=1).mean()) if len(df_r) else np.nan
            e_a[(sub_name, disp)] = float(df_e.mean(axis=1).mean()) if len(df_e) else np.nan
            for dom, row in df_v.iterrows():
                for s_i, val in enumerate(row.values):
                    per_dom_a.append(dict(
                        subset=sub_name, model=disp, key=k, domain=dom, seed=s_i + 1,
                        spearman_rho=float(val),
                        pearson_r=float(df_r.loc[dom].iloc[s_i]) if dom in df_r.index else np.nan,
                        rmse=float(df_e.loc[dom].iloc[s_i]) if dom in df_e.index else np.nan,
                    ))
    atomic_to_csv(pd.DataFrame(per_dom_a), src_dir / '_mega_splits_fig1_panel_a_per_domain_sourcedata.csv', index=False, float_format='%.6f')

    p_rows_a = []
    for sub_name in ('overall', 'stabilizing', 'destabilizing'):
        models_here = [name_map.get(c['name'], c['name']) for c in drawn_a if (sub_name, name_map.get(c['name'], c['name'])) in vals_a]
        if 'ESM-MSR' not in models_here or len(models_here) < 2:
            continue
        common_doms = sorted(set.intersection(*(set(vals_a[(sub_name, m)].index) for m in models_here)))
        d_cnt, _ = make_domain_seed_draws(len(common_doms), B=B, seed=301 + len(p_rows_a), seed_counts=(3,))
        pt_map, rep_map = {}, {}
        for m in models_here:
            arr = vals_a[(sub_name, m)].reindex(common_doms).to_numpy(float)
            pt_map[m], rep_map[m] = boot_domain_seeds(arr, B=B, seed=301 + len(p_rows_a), counts=d_cnt, family=m)
        comps = [m for m in models_here if m != 'ESM-MSR']
        m_clean = len(comps)
        sub_rows = []
        for comp in comps:
            d_arr = rep_map['ESM-MSR'] - rep_map[comp]
            p_one, nf, b_eff = _one_sided_p(d_arr)
            lo_d, hi_d = ci(d_arr)
            sub_rows.append(dict(
                benchmark='MegaScale_mega_splits_test', subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
                resampling_unit='domain_cluster_x_seed', test_type='pairwise',
                msr_model='ESM-MSR', comparator=comp, direction='ESM-MSR > comparator',
                value_msr=pt_map['ESM-MSR'], value_comparator=pt_map[comp],
                pearson_r_msr=r_a[(sub_name, 'ESM-MSR')], pearson_r_comparator=r_a[(sub_name, comp)],
                rmse_msr=e_a[(sub_name, 'ESM-MSR')], rmse_comparator=e_a[(sub_name, comp)],
                delta_favoring_msr=pt_map['ESM-MSR'] - pt_map[comp], ci95_lo=lo_d, ci95_hi=hi_d,
                n_units=len(common_doms), n_variants=n_var_a[sub_name], B=b_eff, n_boot_fail=nf,
                p_one_sided_uncorrected=p_one, bonferroni_m=m_clean,
                p_one_sided_bonferroni=min(1.0, m_clean * p_one),
            ))
        adj_h = holm([r['p_one_sided_uncorrected'] for r in sub_rows])
        for r, ph in zip(sub_rows, adj_h):
            r['p_one_sided_holm'] = float(ph)
        p_rows_a.extend(sub_rows)
    atomic_to_csv(pd.DataFrame(p_rows_a), pval_dir / '_mega_splits_fig1a_stab_destab_pvalues.csv', index=False, float_format='%.6g')
    atomic_write_text(
        pval_dir / '_mega_splits_fig1a_stab_destab_pvalues_annotation.txt',
        f"""Statistical Annotation: _mega_splits_fig1a_stab_destab_pvalues.csv
=====================================================================
Figure / Panel: Supplementary Figure (_mega_splits_fig1), Panel a (Canonical MegaScale `mega_splits` test set: overall, stabilizing ddG > 0, and destabilizing ddG < 0 variants).

Metric Tested:
  Mean per-domain Spearman's rho across the {len(libs)} `mega_splits` test domains (with mean per-domain Pearson's r and RMSE in kcal/mol also reported).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x replicate bootstrap (B = {B:,}, shared Multinomial domain weights across all models; multi-replicate models resampled jointly over replicates).
  One-sided Phipson & Smyth (2010) p-value: p = (1 + #{{b : delta^(b) <= 0}}) / (B + 1).
  Bonferroni correction adjusts within each subset over all m = {len(drawn_a) - 1} comparator models present.
""",
    )

    # Panel b per-domain + p-values
    per_dom_b = []
    vals_b: dict[tuple[str, str], pd.DataFrame] = {}
    r_b: dict[tuple[str, str], float] = {}
    e_b: dict[tuple[str, str], float] = {}
    n_var_b = int((double & np.isfinite(y)).sum())
    for sub_name, (m_sub, which) in cells_b.items():
        for c in drawn_b:
            k = key_for(c, which)
            if k is None or k not in fr.preds:
                continue
            disp = name_map.get(c['name'], c['name'])
            df_v = per_library(fr, k, m_sub, rho_fn, MIN_N)
            df_r = per_library(fr, k, m_sub, _pearson_fn, MIN_N)
            df_e = per_library(fr, k, m_sub, _rmse_fn, MIN_N)
            vals_b[(sub_name, disp)] = df_v
            r_b[(sub_name, disp)] = float(df_r.mean(axis=1).mean()) if len(df_r) else np.nan
            e_b[(sub_name, disp)] = float(df_e.mean(axis=1).mean()) if len(df_e) else np.nan
            for dom, row in df_v.iterrows():
                for s_i, val in enumerate(row.values):
                    per_dom_b.append(dict(
                        subset=sub_name, model=disp, key=k, domain=dom, seed=s_i + 1,
                        spearman_rho=float(val),
                        pearson_r=float(df_r.loc[dom].iloc[s_i]) if dom in df_r.index else np.nan,
                        rmse=float(df_e.loc[dom].iloc[s_i]) if dom in df_e.index else np.nan,
                    ))
    atomic_to_csv(pd.DataFrame(per_dom_b), src_dir / '_mega_splits_fig1_panel_b_per_domain_sourcedata.csv', index=False, float_format='%.6f')

    p_rows_b = []
    for sub_name in ('epistatic', 'additive'):
        models_here = [name_map.get(c['name'], c['name']) for c in drawn_b if (sub_name, name_map.get(c['name'], c['name'])) in vals_b]
        if 'ESM-MSR' not in models_here or len(models_here) < 2:
            continue
        common_doms = sorted(set.intersection(*(set(vals_b[(sub_name, m)].index) for m in models_here)))
        d_cnt, _ = make_domain_seed_draws(len(common_doms), B=B, seed=401 + len(p_rows_b), seed_counts=(3,))
        pt_map, rep_map = {}, {}
        for m in models_here:
            arr = vals_b[(sub_name, m)].reindex(common_doms).to_numpy(float)
            pt_map[m], rep_map[m] = boot_domain_seeds(arr, B=B, seed=401 + len(p_rows_b), counts=d_cnt, family=m)
        comps = [m for m in models_here if m != 'ESM-MSR']
        m_clean = len(comps)
        sub_rows_b = []
        for comp in comps:
            d_arr = rep_map['ESM-MSR'] - rep_map[comp]
            p_one, nf, b_eff = _one_sided_p(d_arr)
            lo_d, hi_d = ci(d_arr)
            sub_rows_b.append(dict(
                benchmark='MegaScale_mega_splits_test_doubles', subset_or_metric=f'per_domain_mean_spearman_{sub_name}',
                resampling_unit='domain_cluster_x_seed', test_type='pairwise',
                msr_model='ESM-MSR', comparator=comp, direction='ESM-MSR > comparator',
                value_msr=pt_map['ESM-MSR'], value_comparator=pt_map[comp],
                pearson_r_msr=r_b[(sub_name, 'ESM-MSR')], pearson_r_comparator=r_b[(sub_name, comp)],
                rmse_msr=e_b[(sub_name, 'ESM-MSR')], rmse_comparator=e_b[(sub_name, comp)],
                delta_favoring_msr=pt_map['ESM-MSR'] - pt_map[comp], ci95_lo=lo_d, ci95_hi=hi_d,
                n_units=len(common_doms), n_variants=n_var_b, B=b_eff, n_boot_fail=nf,
                p_one_sided_uncorrected=p_one, bonferroni_m=m_clean,
                p_one_sided_bonferroni=min(1.0, m_clean * p_one),
            ))
        adj_hb = holm([r['p_one_sided_uncorrected'] for r in sub_rows_b])
        for r, ph in zip(sub_rows_b, adj_hb):
            r['p_one_sided_holm'] = float(ph)
        p_rows_b.extend(sub_rows_b)
    atomic_to_csv(pd.DataFrame(p_rows_b), pval_dir / '_mega_splits_fig1b_doubles_pvalues.csv', index=False, float_format='%.6g')
    atomic_write_text(
        pval_dir / '_mega_splits_fig1b_doubles_pvalues_annotation.txt',
        f"""Statistical Annotation: _mega_splits_fig1b_doubles_pvalues.csv
==================================================================
Figure / Panel: Supplementary Figure (_mega_splits_fig1), Panel b (Canonical MegaScale `mega_splits` test set double mutants: additive vs epistatic scoring).

Metric Tested:
  Mean per-domain Spearman's rho across double-mutant test domains (>= {MIN_N} doubles), comparing ESM-MSR against every comparator under both epistatic (direct double) and additive (summed singles) scoring (with mean per-domain Pearson's r and RMSE in kcal/mol also reported).

Statistical Test & Resampling Procedure:
  Paired nonparametric domain-cluster x replicate bootstrap (B = {B:,}, shared Multinomial domain weights across all models; multi-replicate models resampled jointly over replicates).
  One-sided Phipson & Smyth (2010) p-value: p = (1 + #{{b : delta^(b) <= 0}}) / (B + 1).
  Bonferroni correction adjusts within each subset over all m = {len(drawn_b) - 1} comparator models present.
""",
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Build Main-Text Figure 1 (architecture schematic + MegaScale bars).')
    ap.add_argument('--split', choices=('capped', 'mega'), default='capped')
    ap.add_argument('--scale', type=float, default=4.0, help='Rasterization scale for the SVG schematic (default: 4.0).')
    ap.add_argument('--supp-mega', action='store_true', help='Build supplementary mega_splits Figure 1 (no Panel a, no suptitle) + tables.')
    ap.add_argument('--B', type=int, default=10_000, help='Minimum bootstrap replicates for Figure 1 caches and --supp-mega (default: 10000).')
    args = ap.parse_args(argv)
    if args.supp_mega:
        out = build_supp_mega_splits_figure1(B=args.B, refresh=True)
        print(f'[main_figures:figure1] Saved supplementary mega_splits Figure 1 -> {out}.{{png,pdf}}')
        return 0
    out = build_figure1(split=args.split, B=args.B, schematic_scale=args.scale)
    print(f'[main_figures:figure1] Saved {out}.{{png,pdf}}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
