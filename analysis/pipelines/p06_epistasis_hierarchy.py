#!/usr/bin/env python3
"""Pipeline p06: Epistasis hierarchy (val/test), multi-vs-additive ranking, masking ablations, and main composite.

Consolidates:
  - 06_epistasis.py                          -> results/01_megascale/epistasis/{epistasis_naive_recomputed, epistasis_scatter_dddG,
                                                doubles_pooled_vs_per_library.csv, epistasis_scatter_ddG_doubles, ddg_ranking, lambda_scan}
                                                + results/99_misc/dms3/epistasis_{naive_recomputed,scatter_dddG,lambda_scan}.{csv,pdf,png}
  - 11_publication_figures.py (fig3, fig4)   -> results/01_megascale/epistasis/{spearman_doubles_additive_vs_epistatic*, naive_epistasis_pos_neg_*}
  - 11e_esm3_scoring_variants.py (fig3 part) -> results/01_megascale/epistasis/esm3_scoring_variants
  - 11l_epistatic_vs_additive_pvalues.py     -> results/01_megascale/epistasis/epistatic_vs_additive{,_ndcg96,_ndcg96_rectified}_pvalues.{csv,md,png,pdf}
  - 11h_stacked_stab_epistatic.py            -> results/00_main_text_figs/fig2_fig3_stacked.{png,pdf}
  - 11d + 11b + 11n                          -> results/01_megascale/epistasis/epistasis_levels_bootstrap_{test,val}.csv,
                                                results/01_megascale/epistasis/epistasis_levels_bars_{test,val}{,_cell_mag,_cell_compare}.{png,pdf},
                                                results/00_supplementary_figs/fig5_epistasis_levels_{p0,masking}_{bootstrap,paired}_test.csv,
                                                results/00_supplementary_figs/fig5_epistasis_levels_{p0,masking}_reps_test.npz,
                                                results/00_supplementary_figs/fig5a_epistasis_levels_bars_test_{p0,masking}.{png,pdf},
                                                results/00_main_text_figs/epistasis_levels_e.{png,pdf}
  - 11m_masking_schemes.py                   -> results/00_supplementary_figs/masking_schemes{,_values,_pvalues}.*
  - NEW composite figure                     -> results/00_main_text_figs/epistasis_main_composite.{png,pdf}

Key methodological fixes vs legacy scripts:
  - Runs ONE unified boot_epistasis_models pass on test covering all roster models, SPURS unfrozen, ctx control, and p1/p1_marg masking
    ablations — eliminating the 3x redundant multiprocessing bootstrap across 11d and 11n!
  - Fixes 11n paired_tests delta to use exact point[i0] - point[i] rather than bootstrap replicate mean difference.
  - Runs all 3 metrics of 11l (spearman, ndcg96, ndcg96_rectified) and generates fig2_fig3_stacked automatically.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import rankdata, spearmanr

from esm_msr import epi_metrics as E

from msr_analysis import epistasis as EPI_LIB
from msr_analysis import models as M
from msr_analysis import epistasis as EPI
from msr_analysis import style
from msr_analysis.boot import SpearmanEngine, bootstrap_rho, ci
from msr_analysis.common import epi_rows, out_dir, subframe
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import BASE, FINAL_CTX, REFERENCE, TASKS, atomic_to_csv, atomic_write_text, resolve_family_dir, results_dir
from msr_analysis.registry import MODELS, PER_PROTEIN, tsu_datasets
from msr_analysis.stats import bonferroni, boot_pvalue, fmt_p, model_family_for_seed_pairing, seed_sd, seed_weights_for_family

from . import base_parser, resolve_b
from ._tsu_common import (
    BEST_LABEL,
    MIN_N,
    add_bonferroni_by_group,
    add_esm3_marginal_additive,
    best_other,
    boot_mean,
    boot_reps,
    col_spec,
    compare_grouped,
    compare_pooled,
    count_text,
    diff_df,
    epi_columns,
    fig_width,
    finish_bar_fig,
    load_tsu_test_frame,
    main_columns,
    make_domain_counts,
    mean_val,
    ndcg96_rectified,
    pair_columns,
    per_library,
    rho_fn,
    row_of,
    split_title,
    table_grouped,
    table_pooled,
)

STAGE = 'epistasis_hierarchy'
DESCRIPTION = 'Epistasis hierarchy (val/test), multi vs additive ranking, masking ablations, and main composite'

DMS_DOUBLES = ['GRB2_HUMAN_Faure_2021_binding_domain', 'DLG4_HUMAN_Faure_2021_binding_domain']
LAMBDAS = np.round(np.arange(0, 1.0001, 0.05), 2)

EPI_DESC = '1/2(MT_AB+WT_AB) − WT_A − WT_B'
CTX_DESC = '1/2(~WT_AB+WT_AB) − WT_A − WT_B'
P0_EPI_NAME = f'ESM-MSR p0 · {EPI_DESC}'
P0_CTX_NAME = f'ESM-MSR p0 · {CTX_DESC}'
P1_EPI_NAME = f'ESM-MSR p1 (independent masking) · {EPI_DESC}'
P1M_EPI_NAME = f'ESM-MSR p1 (masked marginal MT) · {EPI_DESC}'
STD_EPI_NAME = f'ESM-MSR · {EPI_DESC}'
STD_CTX_NAME = f'ESM-MSR · {CTX_DESC}'

LEVELS_MAIN = [
    ('naive_rho', 'raw non-additivity ρ'),
    ('beyond_rho', 'floor-corrected ρ'),
    ('line_rho', 'partner ρ'),
    ('cell_rank', 'mutant interaction rank (finest)'),
]
LEVELS_CELL_MAG = [
    ('naive_rho', 'raw non-additivity ρ'),
    ('beyond_rho', 'floor-corrected ρ'),
    ('line_rho', 'partner ρ'),
    ('cell_mag_pooled', 'mutant interaction ρ (finest)'),
]
LEVELS_CELL_COMPARE = [
    ('cell_rank', 'mutant interaction rank\n(col ranks of ddG_AB)'),
    ('cell_mag', 'mutant interaction ρ (block avg)\n(double-centered r)'),
    ('cell_mag_pooled', 'mutant interaction ρ (pooled)\n(double-centered r)'),
    ('cell_mag_gt0', 'mutant interaction ρ (ΔG_add > 0)\n(unsaturated doubles)'),
]
SHORT_CATS = {'zeroshot': 'Zero-shot', 'transfer': 'Retrained', 'supervised': 'Sup.'}

FOOT_HIER = [
    'Epistasis = double-mutant prediction minus additive singles: ESM-MSR = 1/2(MT_AB+WT_AB) − WT_A − WT_B (no linking); Mutate Everything Stage 2, ThermoMPNN-D, SPURS-multi minus',
    "the same seed's singles (3-seed means); ESM3-small-open (Indep. masking − Masked singles); ProteinMPNN (Two-shot − One-shot; 3 decoding-order replicate seeds); ProSST Dual-view, GeoDDG-3D, Rosetta, ESM3ΔG minus sum of singles. Intervals: 95% joint domain × seed bootstrap.",
    "All four levels are evaluated strictly per domain (mean Spearman's ρ across 13 domains; inside each domain d, dG_wt is constant so measured r = δΔΔG − E_d[δΔΔG | ΔG_add] and predicted r' = δΔΔG' − E_d[δΔΔG' | L_A + L_B] share identical conditioning and collapse −ΔG_add to 0.000):",
    "(1) raw non-additivity ρ: per-domain raw δΔΔG; (2) floor-corrected ρ: per-domain floor-subtracted residuals (r', r; adaptive <=15-bin smoother); (3) partner ρ: per-domain site-pair-centered row/column offsets (≥3 doubles); (4) mutant interaction ρ: per-domain NaN-aware double-centered cells (unsmoothed δΔΔG' vs floor-corrected r).",
]


# ----------------------------------------------------------------------------------------------
# 1. Core epistasis metrics, scatters, ddG ranking, and lambda scan (06_epistasis.py)
# ----------------------------------------------------------------------------------------------
def _rmse_boot(fr, mask: np.ndarray, key: str, B: int = 1000, seed: int = 0) -> tuple[float, tuple[float, float], float]:
    sp = fr.spine
    y = sp['dddG_ML'].to_numpy()
    cl = sp['cluster'].astype(str).to_numpy()
    ok = mask & np.isfinite(fr.preds[key]).all(axis=0)
    u, inv = np.unique(cl[ok], return_inverse=True)
    rng = np.random.default_rng(seed)
    e = np.stack([(p[ok] - y[ok]) for p in fr.preds[key]])
    pt = float(np.mean(np.sqrt((e ** 2).mean(1))))
    bias = float(e.mean())
    ns = e.shape[0]
    reps = []
    for _ in range(B):
        c = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u))).astype(float)[inv]
        sw = rng.multinomial(ns, np.full(ns, 1.0 / ns)).astype(float) / ns if ns > 1 else np.ones(1)
        per_seed_rm = np.sqrt(((e ** 2) * c).sum(1) / c.sum())
        reps.append(float(np.dot(sw, per_seed_rm)))
    return pt, ci(reps), bias


def _eval_naive_epistasis_sets(eval_sets: list[str], tsu_pair: list[str], epi_keys: list[str], B: int) -> pd.DataFrame:
    from .p01_benchmarks_external import _fast_bootstrap_rho

    rows = []
    for ds in eval_sets:
        fr = load_frame(ds)
        m = epi_rows(fr)
        keys_ds = [k for k in epi_keys if k in fr.preds]
        sub = subframe(fr, m, y=fr.spine['dddG_ML'].to_numpy(), keys=keys_ds)
        kind = 'protein' if ds in tsu_pair else 'mutation'
        point, reps = _fast_bootstrap_rho({ds: sub}, keys_ds, kind=kind, B=B, seed=3, per_protein=False)
        for k, (r_val, per_seed, n, ng) in point[ds].items():
            lo, hi = ci(reps[ds][k])
            r = dict(
                dataset=ds, key=k, kind=kind, naive_rho=r_val, lo=lo, hi=hi,
                n_doubles=n, n_libraries=ng,
                seed_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan,
                doc_naive_rho=np.nan, doc_global_err=np.nan,
                global_err=np.nan, global_err_lo=np.nan, global_err_hi=np.nan, global_bias=np.nan,
            )
            if ds in tsu_pair:
                rm, (rlo, rhi), bias = _rmse_boot(fr, m, k, B=B)
                r.update(global_err=rm, global_err_lo=rlo, global_err_hi=rhi, global_bias=bias)
            rows.append(r)
    return pd.DataFrame(rows)


def _render_dddg_scatter_grid(sc_sets: list[tuple[str, str]], epi_keys: list[str], style_ov: dict, out_stem, suptitle: str, unit_lbl: str = 'kcal/mol') -> None:
    from scipy.stats import pearsonr

    fig_sc, axes_sc = plt.subplots(len(sc_sets), len(epi_keys), figsize=(3.0 * len(epi_keys), 3.1 * len(sc_sets)), squeeze=False)
    stat_rows = []
    for r_i, (ds, lab) in enumerate(sc_sets):
        fr = load_frame(ds)
        m = epi_rows(fr)
        y_dd = fr.spine['dddG_ML'].to_numpy()
        for c_i, k in enumerate(epi_keys):
            ax = axes_sc[r_i, c_i]
            if k not in fr.preds:
                ax.axis('off')
                continue
            p = fr.preds[k].mean(axis=0)
            ok = m & np.isfinite(p) & np.isfinite(y_dd)
            style.density_scatter(ax, p[ok], y_dd[ok], s=4, cmap='viridis', line=(unit_lbl == 'kcal/mol'), max_points=40000)
            ax.axhline(0, color='#bbb', lw=0.6)
            ax.axvline(0, color='#bbb', lw=0.6)
            if r_i == 0:
                ax.set_title(style.style_of(k, overrides=style_ov.get(k)).label, fontsize=8.5)
            if c_i == 0:
                ax.set_ylabel(f'{lab}\nmeasured δΔΔG ({unit_lbl})' if unit_lbl else f'{lab}\nmeasured epistasis δΔΔG')
            if r_i == len(sc_sets) - 1:
                ax.set_xlabel(f'predicted epistasis ({unit_lbl})' if unit_lbl else 'predicted epistasis (kcal/mol)')
            stat_rows.append(dict(
                dataset=ds, key=k, n_doubles=int(ok.sum()),
                spearman_rho=float(spearmanr(p[ok], y_dd[ok])[0]),
                pearson_r=float(pearsonr(p[ok], y_dd[ok])[0]),
            ))
    fig_sc.suptitle(suptitle, y=1.0, fontsize=10)
    fig_sc.tight_layout()
    style.save(fig_sc, out_stem)
    atomic_to_csv(pd.DataFrame(stat_rows), out_stem.parent / f'{out_stem.name}.csv', index=False, float_format='%.4f')


def _run_lambda_scan_sets(scan_sets: list[tuple[str, str]], tag_lam: str, B: int, out_stem) -> None:
    lam_rows, curves = [], {}
    for ds, _lab in scan_sets:
        fr = load_frame(ds)
        sp_l = fr.spine
        m_l = (sp_l['n_mut'] >= 2).to_numpy() & sp_l['use'].to_numpy()
        A_p, M_p = fr.preds['msrp0:wt'][:, m_l], fr.preds['msrp0:mt'][:, m_l]
        ok = np.isfinite(A_p).all(0) & np.isfinite(M_p).all(0)
        A_p, M_p, y_l = A_p[:, ok], M_p[:, ok], sp_l['y'].to_numpy()[m_l][ok]
        n_l = len(y_l)
        g_l = pd.factorize(sp_l['group'].to_numpy()[m_l][ok])[0] if ds in PER_PROTEIN else np.zeros(n_l, np.int64)
        G_l = int(g_l.max()) + 1
        red = (lambda r: np.nanmean(r)) if G_l > 1 else (lambda r: r[0])
        eng = SpearmanEngine(y_l, g_l, G_l)
        ranks = [[eng.prepare((1 - l_v) * a + l_v * mm) for l_v in LAMBDAS] for a, mm in zip(A_p, M_p)]
        w1 = np.ones(n_l)
        pt = np.array([np.mean([red(eng.rho(ranks[s][i], w1)) for s in range(len(A_p))]) for i in range(len(LAMBDAS))])
        b_lam = B
        rng = np.random.default_rng(1)
        reps_l = np.empty((b_lam, len(LAMBDAS)))
        for b_i in range(b_lam):
            w = rng.multinomial(n_l, np.full(n_l, 1.0 / n_l)).astype(float)
            sw = rng.multinomial(3, np.full(3, 1.0 / 3.0)).astype(float) / 3.0
            ry = eng.ry.ranks(w)
            reps_l[b_i] = [float(np.dot(sw, [red(eng.rho(ranks[s][i], w, ry)) for s in range(len(A_p))])) for i in range(len(LAMBDAS))]
        curves[ds] = (pt, reps_l)
        i0, i5, i1, ib = 0, int(np.where(LAMBDAS == 0.5)[0][0]), len(LAMBDAS) - 1, int(pt.argmax())
        lam_rows.append(dict(
            checkpoint=tag_lam, dataset=ds, n=n_l,
            rho_lam0=pt[i0], rho_lam05=pt[i5], rho_lam1=pt[i1],
            best_lambda=LAMBDAS[ib], rho_best=pt[ib],
            gap_05_to_best=pt[ib] - pt[i5],
            gap_lo=float(np.quantile(reps_l[:, ib] - reps_l[:, i5], 0.025)),
            gap_hi=float(np.quantile(reps_l[:, ib] - reps_l[:, i5], 0.975)),
        ))
    atomic_to_csv(pd.DataFrame(lam_rows), out_stem.parent / f'{out_stem.name}.csv', index=False, float_format='%.4f')
    fig_l, axes_l = plt.subplots(1, len(scan_sets), figsize=(max(3.3 * len(scan_sets), 4.4), 3.3), sharey=False, squeeze=False)
    for ax, (ds, lab) in zip(axes_l[0], scan_sets):
        pt, reps_l = curves[ds]
        lo, hi = np.quantile(reps_l, [0.025, 0.975], axis=0)
        ax.fill_between(LAMBDAS, lo, hi, color='k', alpha=0.15, lw=0)
        ax.plot(LAMBDAS, pt, color='k', lw=1.6, label=tag_lam)
        ax.plot(LAMBDAS[pt.argmax()], pt.max(), 'o', color='k', ms=4)
        ax.axvline(0.5, color='#c0392b', lw=0.8, ls=':')
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel('λ  (fraction of MT epistasis kept)')
    axes_l[0, 0].set_ylabel('ρ on multi-mutants')
    axes_l[0, 0].legend(fontsize=7.5)
    fig_l.tight_layout()
    style.save(fig_l, out_stem)


def run_core_epistasis(B: int, split: str = 'capped') -> None:
    out = out_dir('epistasis', split=split)
    mega = (split == 'mega')
    tsu_pair = tsu_datasets(split)
    epi_keys = ['msrp0:epi', 'me2:epi', 'tmpnnd:epi', 'spursm:epi']
    style_ov = {}
    if mega:
        epi_keys += ['spursum:epi', 'tmpnndpub:epi']
        style_ov['spursm:epi'] = {'label': 'SPURS multi, frozen adapter (vs singles)'}

    # 1a. Naive rho and RMSE recomputed — MegaScale only in 01_megascale/epistasis/, 3-DMS in 99_misc/dms3/
    R_tsu = _eval_naive_epistasis_sets(list(tsu_pair), tsu_pair, epi_keys, B=B)
    atomic_to_csv(R_tsu, out / 'epistasis_naive_recomputed.csv', index=False, float_format='%.4f')

    tsu_xlabels = ['MegaScale val (mega_splits)', 'MegaScale test (mega_splits)'] if mega else ['MegaScale val', 'MegaScale test']
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0 if mega else 4.8), gridspec_kw=dict(width_ratios=[1.05, 1.0]))
    style.dot_panel(
        axes[0], list(tsu_pair), epi_keys,
        {(r.dataset, r.key): r.naive_rho for r in R_tsu.itertuples()},
        {(r.dataset, r.key): (r.lo, r.hi) for r in R_tsu.itertuples()},
        highlight=['msrp0:epi'], ylabel='naive ρ: predicted vs measured δΔΔG (all doubles)',
        xlabels=tsu_xlabels, size=6.5, style_overrides=style_ov,
    )
    axes[0].set_title(f'A  naive ρ; whiskers: 95% library-level bootstrap (B = {B:,})', loc='left', fontsize=9)
    style.dot_panel(
        axes[1], list(tsu_pair), epi_keys,
        {(r.dataset, r.key): r.global_err for r in R_tsu.itertuples()},
        {(r.dataset, r.key): (r.global_err_lo, r.global_err_hi) for r in R_tsu.itertuples()},
        highlight=['msrp0:epi'], ylabel='RMSE of predicted epistasis (kcal/mol)',
        xlabels=tsu_xlabels, size=6.5, style_overrides=style_ov,
    )
    axes[1].set_title('B  global error (lower is better)', loc='left', fontsize=9)
    hs_naive = [
        Line2D([0], [0], label=style.style_of(k, overrides=style_ov.get(k)).label, **style.marker_kwargs(k, size=6.5, overrides=style_ov.get(k)))
        for k in epi_keys
    ]
    fig.legend(
        handles=hs_naive, loc='upper center', bbox_to_anchor=(0.5, 0.995),
        ncol=4, fontsize=7.6, frameon=True, facecolor='white', edgecolor='#cccccc',
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86 if mega else 0.90))
    style.save(fig, out / 'epistasis_naive_recomputed')

    avail_dms_doubles = [d for d in DMS_DOUBLES if (TASKS / f'{d}.csv.gz').exists()]
    if not mega and avail_dms_doubles:
        out_dms = out_dir('dms3')
        R_dms = _eval_naive_epistasis_sets(avail_dms_doubles, tsu_pair, epi_keys, B=B)
        atomic_to_csv(R_dms, out_dms / 'epistasis_naive_recomputed.csv', index=False, float_format='%.4f')
        dms_lbls = {'GRB2_HUMAN_Faure_2021_binding_domain': 'GRB2 bind.', 'DLG4_HUMAN_Faure_2021_binding_domain': 'DLG4 bind.'}
        fig_d, ax_d = plt.subplots(figsize=(7.2, 4.6))
        style.dot_panel(
            ax_d, avail_dms_doubles, epi_keys,
            {(r.dataset, r.key): r.naive_rho for r in R_dms.itertuples()},
            {(r.dataset, r.key): (r.lo, r.hi) for r in R_dms.itertuples()},
            highlight=['msrp0:epi'], ylabel='naive ρ: predicted vs measured epistasis (all doubles)',
            xlabels=[dms_lbls.get(d, d) for d in avail_dms_doubles], size=6.8, style_overrides=style_ov,
        )
        style.model_legend(ax_d, epi_keys, loc='upper left', fontsize=7.6, frameon=True, facecolor='white', edgecolor='#cccccc', style_overrides=style_ov)
        ax_d.set_title(f'3-DMS combinatorial binding sets: naive epistasis ρ (95% mutation-level bootstrap, B = {B:,})', loc='left', fontsize=9.2)
        fig_d.tight_layout()
        style.save(fig_d, out_dms / 'epistasis_naive_recomputed')

    # 1b. Raw dddG scatters (MegaScale only in 01_megascale/epistasis/; GRB2 & DLG4 in 99_misc/dms3/)
    _render_dddg_scatter_grid(
        [(tsu_pair[1], 'MegaScale test (mega_splits)' if mega else 'MegaScale test')],
        epi_keys, style_ov, out / 'epistasis_scatter_dddG',
        suptitle='MegaScale test doubles: predicted vs measured epistasis (seed mean 1–3; dashed = y = x)',
        unit_lbl='kcal/mol',
    )
    if not mega:
        dms_scatter_sets = [
            pair for pair in [
                ('GRB2_HUMAN_Faure_2021_binding_domain', 'GRB2 bind.'),
                ('DLG4_HUMAN_Faure_2021_binding_domain', 'DLG4 bind.'),
            ]
            if (TASKS / f'{pair[0]}.csv.gz').exists()
        ]
        if dms_scatter_sets:
            _render_dddg_scatter_grid(
                dms_scatter_sets,
                epi_keys, style_ov, out_dir('dms3') / 'epistasis_scatter_dddG',
                suptitle='3-DMS combinatorial binding doubles (Faure et al.): predicted vs measured epistasis (seed mean 1–3)',
                unit_lbl='',
            )

    fr_test = load_frame(tsu_pair[1])
    sp_t = fr_test.spine
    y_t = sp_t['y'].to_numpy()
    m_dbl = ((sp_t['n_mut'] == 2) & sp_t['use']).to_numpy()
    groups_t = sp_t['group'].to_numpy()
    items_ddg = [
        ('msrp0:comb', 'ESM-MSR Dual-view'), ('msrp0:wt', 'ESM-MSR WT-view\n(additive)'),
        ('me1', 'Mutate Everything Stage 1'), ('me2', 'Mutate Everything Stage 2'),
        ('tmpnn', 'ThermoMPNN'), ('tmpnnd', 'ThermoMPNN-D'),
        ('spurs', 'SPURS'), ('spursm', 'SPURS-multi'),
    ]
    ddg_rows = []
    for k, _ in items_ddg:
        pooled_l, per_l = [], []
        for p in fr_test.preds[k]:
            ok = m_dbl & np.isfinite(p)
            pooled_l.append(spearmanr(p[ok], y_t[ok])[0])
            r_g = [spearmanr(p[ok & (groups_t == g)], y_t[ok & (groups_t == g)])[0] for g in np.unique(groups_t[ok]) if (ok & (groups_t == g)).sum() >= 3]
            per_l.append(np.nanmean(r_g))
        ddg_rows.append(dict(model=k, pooled_rho=float(np.mean(pooled_l)), per_library_mean_rho=float(np.mean(per_l)), n_doubles=int(m_dbl.sum())))
    T_ddg = pd.DataFrame(ddg_rows)
    atomic_to_csv(T_ddg, out / 'doubles_pooled_vs_per_library.csv', index=False, float_format='%.4f')

    ncol = (len(items_ddg) + 1) // 2
    fig_ddg, axes_ddg = plt.subplots(2, ncol, figsize=(3.0 * ncol, 6.6), sharey=True)
    for ax, (k, ttl) in zip(axes_ddg.ravel(), items_ddg):
        p = fr_test.preds[k].mean(axis=0)
        ok = m_dbl & np.isfinite(p)
        style.density_scatter(ax, p[ok], y_t[ok], s=3, line=True, max_points=30000, label_stats=False)
        r_row = T_ddg[T_ddg['model'] == k].iloc[0]
        ax.set_title(ttl, fontsize=8.8)
        ax.text(
            0.04, 0.96, f'pooled ρ = {r_row.pooled_rho:.3f}\nper-library ρ = {r_row.per_library_mean_rho:.3f}',
            transform=ax.transAxes, va='top', fontsize=8.2,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#cccccc', alpha=0.9),
        )
    for ax in axes_ddg[1]:
        ax.set_xlabel('predicted ddG of the double')
    for ax in axes_ddg[:, 0]:
        ax.set_ylabel('measured ddG (kcal/mol)')
    fig_ddg.suptitle(f'MegaScale test doubles (n = {int(m_dbl.sum()):,}; prediction averaged over seeds 1-3, latent predictions)', y=1.01, fontsize=9)
    fig_ddg.tight_layout()
    style.save(fig_ddg, out / 'epistasis_scatter_ddG_doubles')

    # 1c. Table 2.3: ddG ranking
    ms = ['msrp0:wt', 'msrp0:comb', 'me1', 'me2', 'tmpnn', 'tmpnnd', 'spurs', 'spursm']
    if mega:
        ms += [k for k in ('spursu', 'spursum', 'tmpnnpub', 'tmpnndpub') if k in fr_test.preds]
    rk_rows = []
    for ds, sp_lbl in zip(tsu_pair, ('val', 'test')):
        fr = load_frame(ds)
        sp_d = fr.spine
        dbl = (sp_d['n_mut'] == 2).to_numpy() & sp_d['use'].to_numpy()
        e_m = dbl & np.isfinite(sp_d['dddG_ML'].to_numpy())
        epi_src = ['msrp0:epi', 'me2:epi', 'tmpnnd:epi', 'spursm:epi'] + (['spursum:epi', 'tmpnndpub:epi'] if mega else [])
        epi_src = [k for k in epi_src if k in fr.preds]
        ren = {
            'msrp0:epi': 'msrp0:comb', 'me2:epi': 'me2', 'tmpnnd:epi': 'tmpnnd', 'spursm:epi': 'spursm',
            'spursum:epi': 'spursum', 'tmpnndpub:epi': 'tmpnndpub',
        }
        sets_rk = {
            'all variants': (fr, ms),
            'doubles': (subframe(fr, dbl, keys=ms), ms),
            'dddG of doubles': (subframe(fr, e_m, y=sp_d['dddG_ML'].to_numpy(), keys=epi_src, rename=ren), [ren[k] for k in epi_src]),
        }
        for nm, (f_sub, ks_sub) in sets_rk.items():
            pt_rk, rp_rk = bootstrap_rho({ds: f_sub}, ks_sub, kind='protein', B=B, seed=4, per_protein=True)
            for k, (r_v, per_s, n_v, ng_v) in pt_rk[ds].items():
                lo, hi = ci(rp_rk[ds][k])
                rk_rows.append(dict(
                    split=sp_lbl, metric=nm, model=k, rho=r_v, lo=lo, hi=hi,
                    seed_sd=float(np.std(per_s, ddof=1)) if len(per_s) > 1 else np.nan,
                    n=n_v, n_proteins=ng_v,
                ))
    R_rk = pd.DataFrame(rk_rows)
    atomic_to_csv(R_rk, out / 'ddg_ranking_recomputed.csv', index=False, float_format='%.4f')
    grp_rk = [(s, m) for s in ('val', 'test') for m in ('all variants', 'doubles', 'dddG of doubles')]
    fig_rk, ax_rk = plt.subplots(figsize=(11, 4.4))
    style.dot_panel(
        ax_rk, [f'{s} {m}' for s, m in grp_rk], ms,
        {(f'{r.split} {r.metric}', r.model): r.rho for r in R_rk.itertuples()},
        {(f'{r.split} {r.metric}', r.model): (r.lo, r.hi) for r in R_rk.itertuples()},
        highlight=['msrp0:comb'], ylabel="mean per-protein Spearman's ρ",
        xlabels=[f'{s}\n{m}' for s, m in grp_rk], rot=0, size=6.5,
    )
    style.model_legend(ax_rk, ms, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=8, fontsize=7.5, columnspacing=1.0, handletextpad=0.3)
    ax_rk.set_title(f'Table 2.3: ddG ranking; whiskers 95% protein-level bootstrap (B = {B:,})', loc='left', fontsize=9)
    fig_rk.tight_layout()
    style.save(fig_rk, out / 'ddg_ranking')

    # 1d. Table 2.6: lambda scan — MegaScale in 01_megascale/epistasis/lambda_scan, 3-DMS in 99_misc/dms3/epistasis_lambda_scan
    scan_sets_main = (
        [(tsu_pair[1], 'MegaScale test (mega_splits)')] if mega else
        [(tsu_pair[1], 'MegaScale test'), ('ptmul', 'PTMUL'), ('ptmuld', 'PTMUL-D')]
    )
    tag_lam = 'ESM-MSR (Canonical MegaScale split, 3 seeds)' if mega else 'ESM-MSR (3 seeds)'
    _run_lambda_scan_sets(scan_sets_main, tag_lam, B=B, out_stem=out / 'lambda_scan')
    if not mega:
        scan_sets_dms = [
            pair for pair in [
                ('GRB2_HUMAN_Faure_2021_binding_domain', 'GRB2 bind.'),
                ('DLG4_HUMAN_Faure_2021_binding_domain', 'DLG4 bind.'),
            ]
            if (TASKS / f'{pair[0]}.csv.gz').exists()
        ]
        if scan_sets_dms:
            _run_lambda_scan_sets(scan_sets_dms, tag_lam, B=B, out_stem=out_dir('dms3') / 'epistasis_lambda_scan')


# ----------------------------------------------------------------------------------------------
# 2. Publication epistasis bars (fig3, fig4, fig3_esm3, 11l p-values, 11h stacked, 11m masking)
# ----------------------------------------------------------------------------------------------
def _render_epi_vs_add_table(res: pd.DataFrame, metric: str, out_dir_path) -> None:
    label_map = {
        'msrp0:wt+': 'WT_A + WT_B', 'msrp0:comb': 'Dual-view',
        'me1': 'Stage 1', 'me2': 'Stage 2',
        'tmpnn': 'ThermoMPNN', 'tmpnnd': 'ThermoMPNN-D',
        'spurs': 'SPURS single', 'spursm': 'SPURS-multi',
        'msrrel@0:wt+': 'Masked Singles', 'msrrel@0:comb': 'Indep. masking',
        'pmpnn+': 'One-shot', 'pmpnn': 'Two-shot',
        'geoddg+': 'sum of singles', 'geoddg': 'direct double',
        'rosetta+': 'sum of singles', 'rosetta': 'direct double',
        'esm3dg+': 'sum of singles', 'esm3dg': 'direct double',
        'ddgemb+': 'sum of singles', 'ddgemb': 'direct double',
    }
    res_l = res.assign(additive_label=res['additive'].map(label_map), epistatic_label=res['epistatic'].map(label_map))
    nd = (metric != 'spearman')
    head0 = ['Model', 'Additive →\nepistatic', 'ρ\nadditive', 'ρ\nepistatic', 'Δρ [95% CI]', 'Domains\nepistatic higher', 'p\none-sided', 'p one-sided\n(Bonf)', 'p\ntwo-sided']
    headers = [h.replace('ρ', 'NDCG@96') if nd else h for h in head0]
    rows = [
        [
            r.model, f'{r.additive_label} → {r.epistatic_label}', f'{r.rho_additive:.3f}', f'{r.rho_epistatic:.3f}',
            f'{r.delta:+.3f}  [{r.lo:+.3f}, {r.hi:+.3f}]', f'{r.domains_higher} / {r.n_domains}',
            fmt_p(r.p_one, B=r.B, prefix=''), fmt_p(r.p_one_bonf, B=r.B, prefix=''), fmt_p(r.p_two, B=r.B, prefix=''),
        ]
        for r in res_l.itertuples()
    ]
    sfx = '' if metric == 'spearman' else f'_{metric}'
    stem = out_dir_path / f'epistatic_vs_additive{sfx}_pvalues'
    widths = [2.5, 3.2, 1.25, 1.25, 2.8, 1.5, 1.05, 1.25, 1.05] if nd else [2.5, 3.2, 0.9, 0.9, 2.8, 1.5, 1.05, 1.25, 1.05]
    fig = plt.figure(figsize=(sum(widths) + 0.4, 0.42 * (len(rows) + 1.6) + 0.85))
    ax = fig.add_axes([0.2 / fig.get_figwidth(), 0.62 / fig.get_figheight(), sum(widths) / fig.get_figwidth(), 1 - 0.7 / fig.get_figheight()])
    ax.axis('off')
    t = ax.table(cellText=rows, colLabels=headers, loc='upper left', cellLoc='center', colLoc='center', colWidths=[w / sum(widths) for w in widths], bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor('#cccccc')
        c.set_linewidth(0.6)
        if i == 0:
            c.set_facecolor('#e6e6e6')
            c.set_text_props(fontweight='bold')
            continue
        r = res_l.iloc[i - 1]
        if j == 0:
            c.set_text_props(ha='left', fontweight='bold')
            c._loc = 'left'
        if j == 7 and r.p_one_bonf < 0.05:
            c.set_facecolor('#d6ecd9')
        elif j == 7 and r.delta < 0 and r.p_two < 0.05:
            c.set_facecolor('#f6d5d0')
    b_val = int(res_l['B'].iloc[0])
    n_dom = int(res_l['n_domains'].iloc[0])
    desc = (
        f'Homology-Restricted MegaScale test set, double mutants. Rectified NDCG@96 max(ΔΔG, 0) over {n_dom} domains with a stabilizing double; Δ = epistatic − additive. '
        if metric == 'ndcg96_rectified' else
        f"Homology-Restricted MegaScale test set, double mutants. ρ: mean over {n_dom} test domains (≥ {MIN_N} doubles) of per-domain Spearman's ρ, seeds averaged; Δρ = epistatic − additive. "
    )
    note = desc + f'Paired bootstrap over domains & seeds ({b_val:,} draws shared by all models). One-sided p = P(Δ ≤ 0); Bonferroni over models.'
    fig.text(0.2 / fig.get_figwidth(), 0.5 / fig.get_figheight(), note, fontsize=8.5, color='#444444', va='top', ha='left')
    style.save(fig, stem)
    md_lines = ['| ' + ' | '.join(h.replace('\n', ' ') for h in headers) + ' |', '|' + '---|' * len(headers)] + ['| ' + ' | '.join(r) + ' |' for r in rows]
    atomic_write_text(out_dir_path / f'epistatic_vs_additive{sfx}_pvalues.md', '\n'.join(md_lines) + '\n')


def _draw_pair_brackets(ax, cols: list[dict], T: pd.DataFrame, p_series: pd.Series, subsets=('additive', 'epistatic'), p_name_map: dict | None = None, B_p: int | None = None) -> float:
    nm = p_name_map or {}
    drawn = [c for c in cols if c.get('draw', True)]
    xs, _ = style.layout_grouped_columns(drawn, gap=0.7)
    top = 0.0
    for c, x in zip(drawn, xs):
        r = [T[(T['column'] == c['name']) & (T['subset'] == sub)] for sub in subsets]
        name = nm.get(c['name'], c['name'])
        if name not in p_series.index or not all(len(q) for q in r):
            continue
        hi = max(float(q.iloc[0]['hi']) for q in r)
        y = hi + 0.135
        x0, x1 = x - 0.16, x + 0.16
        h = 0.014
        ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color='#333333', lw=1.0, solid_capstyle='butt', clip_on=False, zorder=9)
        ax.text((x0 + x1) / 2, y + 0.008, fmt_p(float(p_series[name]), B=B_p, prefix='p = '), ha='center', va='bottom', fontsize=8, color='#333333', zorder=9)
        top = max(top, y + 0.075)
    return top


def run_publication_epistasis_bars(B: int, split: str = 'capped') -> tuple[pd.DataFrame, pd.Series | None]:
    out = out_dir('epistasis', split=split)
    fr, _ = load_tsu_test_frame(split=split)
    add_esm3_marginal_additive(fr, split=split)
    sp = fr.spine
    use = sp['use'].to_numpy()
    n_mut = sp['n_mut'].to_numpy()
    double = use & (n_mut == 2)
    dd = sp['dddG_ML'].to_numpy()
    libs = sorted(np.unique(sp['group'].to_numpy()[use]))
    counts = make_domain_counts(libs, B=B, seed=5)
    b_pool = B
    best, _ = best_other(fr)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}
    s_title = f'{split_title(split)} test'

    # Doubles additive vs epistatic
    cols3 = pair_columns(fr, best)
    v3: dict = {}
    T3 = table_grouped(fr, cols3, {'additive': (double, 'singles'), 'epistatic': (double, 'doubles')}, rho_fn, MIN_N, counts, libs, vals=v3)
    atomic_to_csv(T3, out / 'spearman_doubles_additive_vs_epistatic.csv', index=False, float_format='%.4f')
    d_rows = []
    for c in cols3:
        if c['double'] is None or c['single'] not in fr.preds or c['double'] not in fr.preds:
            continue
        va, ve = per_library(fr, c['single'], double, rho_fn, MIN_N), per_library(fr, c['double'], double, rho_fn, MIN_N)
        both = va.index.intersection(ve.index)
        pt, lo, hi, n = boot_mean(diff_df(ve, va, both), libs, counts)
        d_rows.append(dict(column=c['name'], delta=pt, lo=lo, hi=hi, n_libraries=n))
    atomic_to_csv(pd.DataFrame(d_rows), out / 'spearman_doubles_additive_vs_epistatic_paired_difference.csv', index=False, float_format='%.4f')

    gain = 'gain (epistatic - additive)'
    p3 = []
    for c in cols3:
        if (c['name'], 'additive') in v3 and (c['name'], 'epistatic') in v3:
            _ka, va, _ma, _ya = v3[(c['name'], 'additive')]
            _ke, ve, _me, _ye = v3[(c['name'], 'epistatic')]
            both = va.index.intersection(ve.index)
            d = diff_df(ve, va, both)
            v3[(c['name'], gain)] = (None, d, None, None)
            p3.append(row_of('own gain', f"{name_map.get(c['name'], c['name'])} (epistatic)", f"{name_map.get(c['name'], c['name'])} (additive)", mean_val(ve.loc[both]), mean_val(va.loc[both]), mean_val(d), boot_reps(d, libs, counts), len(both), 'domains', 'mean over domains', name_map))
    p3_all = compare_grouped(fr, v3, ['additive', 'epistatic', gain], counts, libs, name_map=name_map) + p3
    atomic_to_csv(add_bonferroni_by_group(pd.DataFrame(p3_all)), out / 'spearman_doubles_additive_vs_epistatic_pvalues.csv', index=False, float_format='%.4g')

    fig3, ax3 = plt.subplots(figsize=(fig_width(cols3), 4.9))
    style.bar_panel(
        ax3, cols3, T3, ('additive', 'epistatic'),
        (count_text(T3, 'additive', 'additive: singles model summed'), count_text(T3, 'epistatic', 'epistatic: model scores the double')),
        "Spearman's ρ, double mutants", (0.0, 1.12),
    )
    finish_bar_fig(fig3, f'{s_title} doubles, additive version against epistatic version; 95% intervals from resampling domains (B = {B:,})', [])
    style.save(fig3, out / 'spearman_doubles_additive_vs_epistatic')

    # Naive epistasis positive vs negative (grouped and pooled)
    erows = epi_rows(fr)
    cells4 = {'positive': (erows & (dd > 0), 'doubles'), 'negative': (erows & (dd < 0), 'doubles')}
    cols4 = epi_columns(fr, best)
    v4: dict = {}
    Tg = table_grouped(fr, cols4, cells4, rho_fn, MIN_N, counts, libs, y=dd, vals=v4)
    Og = table_grouped(fr, cols4, {'overall': (erows, 'doubles')}, rho_fn, MIN_N, counts, libs, y=dd, vals=v4)
    atomic_to_csv(pd.concat([Tg, Og]), out / 'naive_epistasis_pos_neg_grouped.csv', index=False, float_format='%.4f')
    atomic_to_csv(add_bonferroni_by_group(pd.DataFrame(compare_grouped(fr, v4, ['positive', 'negative', 'overall'], counts, libs, name_map=name_map))), out / 'naive_epistasis_pos_neg_grouped_pvalues.csv', index=False, float_format='%.4g')

    rp4: dict = {}
    Tp = table_pooled(fr, cols4, {**cells4, 'overall': (erows, 'doubles')}, dd, B_=b_pool, reps_out=rp4)
    atomic_to_csv(Tp, out / 'naive_epistasis_pos_neg_pooled.csv', index=False, float_format='%.4f')
    atomic_to_csv(add_bonferroni_by_group(pd.DataFrame(compare_pooled(Tp, rp4, ['positive', 'negative', 'overall'], name_map=name_map))), out / 'naive_epistasis_pos_neg_pooled_pvalues.csv', index=False, float_format='%.4g')

    for tab, ov, stem, yl in (
        (Tg, Og, 'naive_epistasis_pos_neg_grouped', 'naive epistasis ρ (mean over domains)'),
        (Tp[Tp['subset'] != 'overall'], Tp[Tp['subset'] == 'overall'], 'naive_epistasis_pos_neg_pooled', 'naive epistasis ρ, pooled over domains'),
    ):
        drawn = [c['name'] for c in cols4 if c.get('draw', True)]
        lo_min = min(tab[tab['column'].isin(drawn)]['lo'].min(), ov[ov['column'].isin(drawn)]['lo'].min())
        ylo = float(np.floor((lo_min - 0.02) / 0.05) * 0.05)
        fig4, ax4 = plt.subplots(figsize=(fig_width(cols4), 5.15 - 2.0 * (1.6 - (1.0 - ylo))))
        style.bar_panel(
            ax4, cols4, tab, ('positive', 'negative'),
            (count_text(tab, 'positive', 'positive epistasis, δΔΔG > 0'), count_text(tab, 'negative', 'negative epistasis, δΔΔG < 0')),
            yl, (ylo, 1.0), overall_df=ov, overall_label=f'overall (n = {int(ov.n_variants.max()):,})', zero_line=True,
        )
        ax4.set_xlabel(f'predicted epistasis ({EPI_DESC} for ESM-MSR; Indep. masking − Masked singles for ESM3-small-open; Two-shot − One-shot for ProteinMPNN; direct − sum of singles for others)', fontsize=8.0)
        finish_bar_fig(fig4, f'{s_title} doubles with both singles measured: predicted vs measured δΔΔG; 95% intervals from resampling domains', [], top=0.95)
        style.save(fig4, out / stem)

    if split != 'capped':
        return T3, None

    # ESM3 scoring variants (11e, epistasis part)
    if 'esm3avg' in fr.preds and 'esm3mm+' in fr.preds:
        cols3_e = pair_columns(fr, best)
        grey = [M.color('ESM3-small-open'), '#aab7b8', '#4d5656']
        three3 = [
            col_spec('ESM3 unmasked', 'zeroshot', grey[0], 'ESM3-small-open\nunmasked\nsingles → double', 'esm3unm:wt', 'esm3unm'),
            col_spec('ESM3 independent masking', 'zeroshot', grey[1], 'ESM3-small-open\nMasked Singles →\nIndep. masking', 'esm3ind+', 'esm3avg'),
            col_spec('ESM3 masked marginal', 'zeroshot', grey[2], 'ESM3-small-open\nmasked marginal\nsingles → double', 'esm3mm+', 'esm3mm'),
        ]
        idx_e = next(i for i, c in enumerate(cols3_e) if c['name'] == 'ESM3-small-open')
        cols3_e = cols3_e[:idx_e] + three3 + cols3_e[idx_e + 1:]
        T3e = table_grouped(fr, cols3_e, {'additive': (double, 'singles'), 'epistatic': (double, 'doubles')}, rho_fn, MIN_N, counts, libs)
        atomic_to_csv(T3e, out / 'esm3_scoring_variants.csv', index=False, float_format='%.4f')
        fig3e, ax3e = plt.subplots(figsize=(1.2 * fig_width(cols3_e), 4.9))
        style.bar_panel(
            ax3e, cols3_e, T3e, ('additive', 'epistatic'),
            (count_text(T3e, 'additive', 'additive: singles model summed'), count_text(T3e, 'epistatic', 'epistatic: model scores the double')),
            "Spearman's ρ, double mutants", (0.0, 1.12), tick_fs=7.8,
        )
        finish_bar_fig(fig3e, f'{s_title} doubles, additive vs epistatic version, ESM3-small-open scored three ways (B = {B:,})', [])
        style.save(fig3e, out / 'esm3_scoring_variants')

    # 11l: Epistatic vs additive p-values (Spearman & Rectified NDCG@96)
    keep_11l = ['ProSST', 'ProteinMPNN', 'ESM3-small-open', 'ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS', 'best other ddG', 'Rosetta', 'ESM3ΔG']
    b_11l = B
    libs_dbl = sorted(np.unique(sp['group'].to_numpy()[double]))
    counts_11l = make_domain_counts(libs_dbl, B=b_11l, seed=5)
    p_spearman_ser = None
    for m_key, (sfx, fn_m, mn_m) in (
        ('spearman', ('', rho_fn, MIN_N)),
        ('ndcg96_rectified', ('_ndcg96_rectified', ndcg96_rectified, 1)),
    ):
        l_rows = []
        for c in cols3:
            if c['name'] not in keep_11l or c['double'] is None:
                continue
            ka, ke = c['single'], c['double']
            va, ve = per_library(fr, ka, double, fn_m, mn_m), per_library(fr, ke, double, fn_m, mn_m)
            both = va.index.intersection(ve.index)
            d = diff_df(ve, va, both)
            reps = boot_reps(d, libs_dbl, counts_11l)
            reps = reps[np.isfinite(reps)]
            dom = d.mean(axis=1)
            lo, hi = np.percentile(reps, [2.5, 97.5])
            lbl = name_map.get(c['name'], c['name'])
            l_rows.append(dict(
                model=lbl, additive=ka, epistatic=ke, n_domains=len(both), n_seeds=va.shape[1],
                rho_additive=float(va.loc[both].mean(axis=1).mean()),
                rho_epistatic=float(ve.loc[both].mean(axis=1).mean()),
                delta=float(dom.mean()), lo=float(lo), hi=float(hi),
                domains_higher=int((dom > 0).sum()),
                p_one=float(max((reps <= 0).mean(), 1.0 / (len(reps) + 1))),
                p_two=float(max(2 * min((reps <= 0).mean(), (reps >= 0).mean()), 1.0 / (len(reps) + 1))),
                B=b_11l,
            ))
        df_11l = pd.DataFrame(l_rows)
        df_11l['p_one_bonf'] = bonferroni(df_11l['p_one'].to_numpy())
        atomic_to_csv(df_11l, out / f'epistatic_vs_additive{sfx}_pvalues.csv', index=False, float_format='%.5g')
        _render_epi_vs_add_table(df_11l, m_key, out)
        if m_key == 'spearman':
            p_spearman_ser = df_11l.set_index('model')['p_one']

    # Main-text Figure 1 (vertical architecture schematic 'a' + stacked b/c/d panels)
    mega_dir = results_dir('megascale', split=split, create=False)
    f1_csv = mega_dir / 'ndcg96_singles_doubles.csv'
    f2_csv = mega_dir / 'spearman_stab_destab.csv'
    cols2 = main_columns(fr, best)
    if f1_csv.exists():
        t1 = pd.read_csv(f1_csv)
    else:
        single = use & (sp['n_mut'].to_numpy() == 1)
        T1_tmp = table_grouped(fr, cols2, {'singles': (single, 'singles'), 'doubles': (double, 'doubles')}, ndcg96_rectified, 1, counts, libs)
        ov1_tmp = table_grouped(fr, cols2, {'overall': (use, 'all')}, ndcg96_rectified, 1, counts, libs)
        t1 = pd.concat([T1_tmp, ov1_tmp], ignore_index=True)
    if f2_csv.exists():
        t2 = pd.read_csv(f2_csv)
    else:
        y = sp['y'].to_numpy()
        T2_tmp = table_grouped(fr, cols2, {'stabilizing': (use & (y > 0), 'all'), 'destabilizing': (use & (y < 0), 'all')}, rho_fn, MIN_N, counts, libs)
        ov2_tmp = table_grouped(fr, cols2, {'overall': (use, 'all')}, rho_fn, 3, counts, libs)
        t2 = pd.concat([T2_tmp, ov2_tmp], ignore_index=True)
    try:
        from analysis.main_figures.figure1 import build_figure1
        build_figure1(split=split, t1=t1, t2=t2, t3=T3, p_spearman_ser=p_spearman_ser, B_p=b_11l)
    except Exception as exc:
        print(f'[p06] Skipping figure1 composite: {exc}')

    # 11m: Masking schemes supplement (ESM3-small-open & ESM-MSR across unmasked, independent, marginal)
    out_supp = out_dir('supplementary_figs')
    f_mask = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0', 'FINAL_p1', 'FINAL_p1_marg'])
    if (
        f_mask is not None
        and all(f'{fam}:comb' in f_mask.preds for fam in ('FINAL_p0', 'FINAL_p1', 'FINAL_p1_marg'))
        and 'esm3unm' in fr.preds
        and 'esm3avg' in fr.preds
        and 'esm3mm' in fr.preds
    ):
        fr.preds['ESM3-small-open:unm'] = fr.preds['esm3unm']
        fr.preds['ESM3-small-open:ind'] = fr.preds['esm3avg']
        fr.preds['ESM3-small-open:mar'] = fr.preds['esm3mm']
        for tag, fam in (('unm', 'FINAL_p0'), ('ind', 'FINAL_p1'), ('mar', 'FINAL_p1_marg')):
            fr.preds[f'ESM-MSR:{tag}'] = f_mask.preds[f'{fam}:comb']
        counts_m = make_domain_counts(libs, B=b_11l, seed=5)
        vals_m, bars_m, pairs_m = {}, [], []
        for model_nm in ('ESM3-small-open', 'ESM-MSR'):
            for sch in ('unm', 'ind', 'mar'):
                v = per_library(fr, f'{model_nm}:{sch}', double, rho_fn, MIN_N)
                vals_m[(model_nm, sch)] = v
                mn_v, lo_v, hi_v, n_v = boot_mean(v, libs, counts_m)
                bars_m.append(dict(model=model_nm, subset='doubles', scheme=sch, rho=mn_v, lo=lo_v, hi=hi_v, n_domains=n_v))
            for sa, sb in (('unm', 'mar'), ('ind', 'mar'), ('unm', 'ind')):
                va, vb = vals_m[(model_nm, sa)], vals_m[(model_nm, sb)]
                both = va.index.intersection(vb.index)
                d = diff_df(va, vb, both)
                reps = boot_reps(d, libs, counts_m)
                reps = reps[np.isfinite(reps)]
                lo_p, hi_p = np.percentile(reps, [2.5, 97.5])
                pairs_m.append(dict(
                    model=model_nm, subset='doubles', scheme_a=sa, scheme_b=sb,
                    delta=float(d.mean(axis=1).mean()), lo=float(lo_p), hi=float(hi_p), n_domains=len(both),
                    p_two=boot_pvalue(reps, null=0.0, alternative='two-sided'),
                    p_one_a_beats_b=boot_pvalue(reps, null=0.0, alternative='greater'),
                    B=b_11l,
                ))
        df_bars_m, df_pairs_m = pd.DataFrame(bars_m), pd.DataFrame(pairs_m)
        atomic_to_csv(df_bars_m, out_supp / 'masking_schemes_values.csv', index=False, float_format='%.5g')
        atomic_to_csv(df_pairs_m, out_supp / 'masking_schemes_pvalues.csv', index=False, float_format='%.5g')
        md_m = ['| model | subset | A vs B | Δρ (A − B) [95% CI] | p two-sided | p one-sided (A beats B) |', '|---|---|---|---|---|---|']
        for r in df_pairs_m.itertuples():
            md_m.append(f'| {r.model} | {r.subset} | {r.scheme_a} vs {r.scheme_b} | {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {fmt_p(r.p_two, B=r.B, prefix="")} | {fmt_p(r.p_one_a_beats_b, B=r.B, prefix="")} |')
        atomic_write_text(out_supp / 'masking_schemes_pvalues.md', '\n'.join(md_m) + '\n')

        fig_ms, ax_ms = plt.subplots(figsize=(7.6, 5.4))
        off_m = {'unm': -0.28, 'ind': 0.0, 'mar': 0.28}
        ax_ms.set_axisbelow(True)
        ax_ms.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        for i_m, model_nm in enumerate(('ESM3-small-open', 'ESM-MSR')):
            color = M.color(model_nm)
            top_h = {}
            for sch in ('unm', 'ind', 'mar'):
                r = df_bars_m[(df_bars_m['model'] == model_nm) & (df_bars_m['scheme'] == sch)].iloc[0]
                x = i_m + off_m[sch]
                kw_b = (
                    dict(color=color, alpha=1.0, edgecolor='black', lw=0.8) if sch == 'unm' else
                    dict(color=color, alpha=0.62, edgecolor='black', lw=0.8) if sch == 'ind' else
                    dict(color=color, alpha=0.3, edgecolor=color, hatch='////', lw=0.8)
                )
                ax_ms.bar(x, r.rho, 0.26, zorder=3, **kw_b)
                ax_ms.errorbar(x, r.rho, yerr=[[max(r.rho - r.lo, 0)], [max(r.hi - r.rho, 0)]], fmt='none', ecolor=style.RING, elinewidth=1.3, capsize=2.5, zorder=5)
                ax_ms.text(x, r.hi + 0.012, f'{r.rho:.2f}', ha='center', va='bottom', fontsize=8, rotation=90, zorder=8, bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5))
                top_h[sch] = r.hi
            q_fn = lambda sa, sb: df_pairs_m[(df_pairs_m['model'] == model_nm) & (df_pairs_m['scheme_a'] == sa) & (df_pairs_m['scheme_b'] == sb)].iloc[0]
            for sa, sb, y_br in (('ind', 'mar', max(top_h['ind'], top_h['mar']) + 0.115), ('unm', 'mar', max(max(top_h['ind'], top_h['mar']) + 0.20, top_h['unm'] + 0.115))):
                x0, x1 = i_m + off_m[sa], i_m + off_m[sb]
                ax_ms.plot([x0, x0, x1, x1], [y_br - 0.012, y_br, y_br, y_br - 0.012], color='#333333', lw=0.9, solid_capstyle='butt', clip_on=False, zorder=9)
                ax_ms.text((x0 + x1) / 2, y_br + 0.006, fmt_p(q_fn(sa, sb).p_two, B=b_11l, prefix='p = '), ha='center', va='bottom', fontsize=7.6, color='#333333', zorder=9)
        ax_ms.set_xticks([0, 1])
        ax_ms.set_xticklabels(['ESM3-small-open', 'ESM-MSR'], fontsize=10.5)
        ax_ms.set_xlim(-0.55, 1.55)
        ax_ms.set_ylim(0.0, 1.18)
        ax_ms.set_yticks(np.arange(0, 1.01, 0.2))
        ax_ms.set_ylabel(f"Spearman's ρ on double mutants (mean over {int(df_bars_m['n_domains'].max())} test domains)")
        h_ms = [
            Patch(fc='#555555', ec='black', label='Unmasked'),
            Patch(fc='#555555', alpha=0.62, ec='black', label='One-at-a-time masking'),
            Patch(fc='#555555', alpha=0.3, ec='#555555', hatch='////', label='Masked marginal'),
        ]
        ax_ms.legend(handles=h_ms, ncol=1, loc='upper left', fontsize=8.5, frameon=True, facecolor='white', edgecolor='#cccccc')
        fig_ms.tight_layout()
        plt.close(fig_ms)
        build_supp_figure4(df_bars_m=df_bars_m, df_pairs_m=df_pairs_m)

    return T3, p_spearman_ser


def build_supp_figure4(
    df_bars_m: pd.DataFrame | None = None,
    df_pairs_m: pd.DataFrame | None = None,
) -> Path:
    """Build Supplementary Figure 4 (`00_supplementary_figs/supp_figure4.{png,pdf}`).

    Comparison of masking strategies (Unmasked, One-at-a-time masking, Masked marginal)
    on Homology-Restricted MegaScale test double mutants for:
      a. ESM3-small-open (zero-shot)
      b. ESM-MSR (fine-tuned)
    """
    out_supp = out_dir('supplementary_figs')
    if df_bars_m is None:
        df_bars_m = pd.read_csv(out_supp / 'masking_schemes_values.csv')
    if df_pairs_m is None:
        df_pairs_m = pd.read_csv(out_supp / 'masking_schemes_pvalues.csv')

    n_dom = int(df_bars_m['n_domains'].max())
    B_val = int(df_pairs_m['B'].iloc[0]) if 'B' in df_pairs_m.columns and len(df_pairs_m) else 10000

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.4, 5.4), sharey=True, facecolor='white')
    schemes = [
        ('unm', 'Unmasked'),
        ('ind', 'One-at-a-time\nmasking'),
        ('mar', 'Masked\nmarginal'),
    ]
    xs = np.arange(len(schemes), dtype=float)

    for ax, model_nm, title_lbl in (
        (ax_a, 'ESM3-small-open', 'ESM3-small-open (zero-shot)'),
        (ax_b, 'ESM-MSR', 'ESM-MSR (fine-tuned)'),
    ):
        color = M.color(model_nm)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        top_h = {}
        for idx_s, (sch, _lbl) in enumerate(schemes):
            r = df_bars_m[(df_bars_m['model'] == model_nm) & (df_bars_m['scheme'] == sch)].iloc[0]
            kw_b = (
                dict(color=color, alpha=1.0, edgecolor='black', lw=0.9) if sch == 'unm' else
                dict(color=color, alpha=0.62, edgecolor='black', lw=0.9) if sch == 'ind' else
                dict(color=color, alpha=0.30, edgecolor=color, hatch='////', lw=0.9)
            )
            ax.bar(xs[idx_s], r.rho, width=0.56, zorder=3, **kw_b)
            ax.errorbar(
                xs[idx_s], r.rho,
                yerr=[[max(r.rho - r.lo, 0)], [max(r.hi - r.rho, 0)]],
                fmt='none', ecolor=style.RING, elinewidth=1.4, capsize=3.2, zorder=5,
            )
            ax.text(
                xs[idx_s], r.hi + 0.014, f'{r.rho:.2f}',
                ha='center', va='bottom', fontsize=9.0, fontweight='bold' if sch == 'unm' else 'normal',
                color='#111111', zorder=8,
            )
            top_h[sch] = float(r.hi)

        idx_map = {'unm': 0.0, 'ind': 1.0, 'mar': 2.0}
        def _q(sa, sb):
            return df_pairs_m[(df_pairs_m['model'] == model_nm) & (df_pairs_m['scheme_a'] == sa) & (df_pairs_m['scheme_b'] == sb)].iloc[0]

        y1 = max(top_h['ind'], top_h['mar']) + 0.085
        y2 = max(y1 + 0.095, top_h['unm'] + 0.085)
        for sa, sb, y_br in (('ind', 'mar', y1), ('unm', 'mar', y2)):
            x0, x1 = idx_map[sa], idx_map[sb]
            ax.plot([x0, x0, x1, x1], [y_br - 0.014, y_br, y_br, y_br - 0.014],
                    color='#333333', lw=1.0, solid_capstyle='butt', clip_on=False, zorder=9)
            p_txt = fmt_p(float(_q(sa, sb).p_two), B=B_val, prefix='p = ').replace('= <', '<')
            ax.text((x0 + x1) / 2, y_br + 0.008, p_txt, ha='center', va='bottom', fontsize=8.4,
                    fontweight='bold' if float(_q(sa, sb).p_two) < 0.05 else 'normal', color='#222222', zorder=9)

        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in schemes], fontsize=9.4)
        ax.set_xlim(-0.55, 2.55)
        ax.set_title(title_lbl, fontsize=10.6, fontweight='bold', loc='left', pad=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    ax_a.set_ylim(0.0, 1.12)
    ax_a.set_yticks(np.arange(0, 1.01, 0.2))
    ax_a.set_ylabel(f"Spearman's ρ on double mutants\n(mean over {n_dom} test domains)", fontsize=10.2)
    ax_b.tick_params(axis='y', labelleft=False)

    fig.subplots_adjust(left=0.095, right=0.980, top=0.895, bottom=0.125, wspace=0.14)
    fig.canvas.draw()
    pb = ax_b.get_position()
    fig.text(0.014, 0.975, 'a', ha='left', va='top', fontsize=14, fontweight='bold')
    fig.text(pb.x0 - 0.042, 0.975, 'b', ha='left', va='top', fontsize=14, fontweight='bold')

    out_path = out_supp / 'supp_figure4'
    style.save(fig, out_path)
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    note = (
        f'Supplementary Figure — Masking strategies on MegaScale test double mutants\n'
        f'==========================================================================\n\n'
        f"Homology-Restricted MegaScale test double mutants (mean per-domain Spearman's ρ across {n_dom} test domains; 3 seeds averaged for ESM-MSR). "
        f'Whiskers show 95% joint domain x seed bootstrap CIs (B = {B_val:,}); brackets show two-sided paired bootstrap p-values.\n'
        f'a. Zero-shot ESM3-small-open (per_res_plddt = 1.0) across unmasked, one-at-a-time masking, and masked marginal.\n'
        f'b. Fine-tuned ESM-MSR across unmasked, one-at-a-time masking, and masked marginal.\n'
    )
    atomic_write_text(ann_dir / 'supp_figure4.txt', note)
    return out_path


# ----------------------------------------------------------------------------------------------
# 3. Unified 5-level epistasis hierarchy bootstrap & figures (11d + 11b + 11n) + Main Composite
# ----------------------------------------------------------------------------------------------
def _ctx_rev_for_seed(sp: pd.DataFrame, split_key: str, seed: int) -> np.ndarray | None:
    folder = 'splits_oct06_capped-test' if split_key == 'test' else 'splits_oct06_capped-val'
    f = None
    for base_root in (FINAL_CTX / 'predictions' / folder, FINAL_CTX / folder):
        for ckpt_sub in ('checkpoints', 'final_checkpoints'):
            sub = base_root / ckpt_sub
            if sub.is_dir():
                cand = resolve_family_dir(sub, 'FINAL_p0') / f's{seed}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv'
                if cand.exists():
                    f = cand
                    break
        if f is not None:
            break
    if f is None:
        return None
    c = pd.read_csv(f, usecols=['code', 'mut_type', 'mt_lora_pred'], low_memory=False)
    c['code'], c['mut_type'] = c['code'].astype(str), c['mut_type'].astype(str)
    c = c.drop_duplicates(['code', 'mut_type'])
    arr = pd.DataFrame({'code': sp['code'].astype(str), 'mut_type': sp['mut']}).merge(c, on=['code', 'mut_type'], how='left')['mt_lora_pred'].to_numpy(float)
    return arr if np.isfinite(arr).any() else None


def _hier_entry(csv_name: str, model: str, label: str | None = None, color: str | None = None) -> tuple[str, str, str, str]:
    m = M.BY_NAME[model]
    disp = label or (M.version_label(model, 1) if m.two_versions and model != 'ESM-MSR' else m.name)
    return (csv_name, m.group, color or m.color, disp)


def hier_entries_deployed() -> list[tuple[str, str, str, str]]:
    """Canonical Panel a / Main Fig. 2e labels (deployed double_AB − single_add)."""
    return [
        _hier_entry('ProSST', 'ProSST', r'ProSST ($\mathsf{Dual_{AB} - WT_{add}}$)'),
        _hier_entry('ProteinMPNN', 'ProteinMPNN', r'ProteinMPNN (Two-shot$_{\mathsf{AB}}$ − One-shot$_{\mathsf{add}}$)'),
        _hier_entry('ESM3-small-open', 'ESM3-small-open', r'ESM3-small-open (Indep.$_{\mathsf{AB}}$ − Masked$_{\mathsf{add}}$)'),
        _hier_entry(P0_EPI_NAME, 'ESM-MSR', r'ESM-MSR ($\mathsf{Dual_{AB} - WT_{add}}$)'),
        _hier_entry(P0_CTX_NAME, 'ESM-MSR', 'ESM-MSR (Dual-WT adapters*)', M.VARIANT_COLOR['ESM-MSR ctx ctrl']),
        _hier_entry('ME stage 2', 'MutateEverything', r'Mutate Everything ($\mathsf{2_{AB} - 1_{add}}$)'),
        _hier_entry('ThermoMPNN-D', 'ThermoMPNN', r'ThermoMPNN ($\mathsf{-D_{AB} - 1_{add}}$)'),
        _hier_entry('SPURS multi', 'SPURS', r'SPURS ($\mathsf{-multi_{AB} - 1_{add}}$)'),
        _hier_entry('GeoDDG-3D', 'GeoDDG-3D', r'GeoDDG-3D ($\mathsf{AB - add}$)'),
        _hier_entry('Rosetta', 'Rosetta', r'Rosetta ($\mathsf{AB - add}$)'),
    ]


def hier_entries_self_consistent() -> list[tuple[str, str, str, str]]:
    """Canonical Panel b labels (within-model double_AB − double_add / SPURS -multi epistasis head)."""
    return [
        _hier_entry('ProSST', 'ProSST', r'ProSST ($\mathsf{Dual_{AB} - Dual_{add}}$)'),
        _hier_entry('ProteinMPNN', 'ProteinMPNN', r'ProteinMPNN (Two-shot$_{\mathsf{AB}}$ − One-shot$_{\mathsf{add}}$)'),
        _hier_entry('ESM3-small-open', 'ESM3-small-open', r'ESM3-small-open (Indep.$_{\mathsf{AB}}$ − Indep.$_{\mathsf{add}}$)'),
        _hier_entry(P0_EPI_NAME, 'ESM-MSR', r'ESM-MSR ($\mathsf{Dual_{AB} - Dual_{add}}$)'),
        _hier_entry(P0_CTX_NAME, 'ESM-MSR', 'ESM-MSR (Dual-WT adapters*)', M.VARIANT_COLOR['ESM-MSR ctx ctrl']),
        _hier_entry('ME stage 2', 'MutateEverything', r'Mutate Everything ($\mathsf{2_{AB} - 2_{add}}$)'),
        _hier_entry('ThermoMPNN-D', 'ThermoMPNN', r'ThermoMPNN ($\mathsf{-D_{AB} - 1_{add}}$)'),
        _hier_entry('SPURS multi', 'SPURS', 'SPURS (-multi epistasis head)'),
        _hier_entry('GeoDDG-3D', 'GeoDDG-3D', r'GeoDDG-3D ($\mathsf{AB - add}$)'),
        _hier_entry('Rosetta', 'Rosetta', r'Rosetta ($\mathsf{AB - add}$)'),
    ]


def _draw_hierarchy_axes(axes, T: pd.DataFrame, model_entries: list[tuple[str, str, str, str]], levels: list[tuple[str, str]], overlay_sub0: bool = False, compact_fonts: bool = False, xt_fontsize: float | None = None) -> None:
    cols = [dict(name=n, cat=c, color=col, label=lab) for n, c, col, lab in model_entries if (T['model'] == n).any()]
    xs, spans = style.layout_grouped_columns(cols, gap=1.25)
    metric_names = [m for m, _ in levels] + ([f'{m}_sub0' for m, _ in levels] if overlay_sub0 else [])
    sub_T = T[T['metric'].isin(metric_names) & T['model'].isin([c['name'] for c in cols])]
    lo_ = float(np.nanmin(sub_T[['lo', 'value']].to_numpy()))
    hi_ = float(np.nanmax(sub_T[['hi', 'value']].to_numpy()))
    ylim = (min(-0.12, lo_ - 0.04), max(0.52 if len(levels) == 4 else 0.90, hi_ + 0.25))
    top = 0.016 * (ylim[1] - ylim[0])
    dash_hw = 0.45
    fs_val = 7.4 if compact_fonts else 8.3
    fs_xt = xt_fontsize if xt_fontsize is not None else (9.2 if compact_fonts else 11.0)
    fs_ttl = 10.5 if compact_fonts else (11.5 if any('\n' in t for _, t in levels) else 13.0)

    for idx, (ax, (metric, level_title)) in enumerate(zip(axes, levels)):
        ax.set_box_aspect(1)
        if metric == 'naive_rho':
            r_ctrl = T[(T['model'] == '−dG_add') & (T['metric'] == 'naive_rho')]
            if len(r_ctrl) and np.isfinite(r_ctrl.iloc[0]['value']):
                ax.axhline(float(r_ctrl.iloc[0]['value']), color='#c0392b', ls=':', lw=1.8, zorder=2.6)
        for c, x in zip(cols, xs):
            r = T[(T['model'] == c['name']) & (T['metric'] == metric)].iloc[0]
            val_sub0 = np.nan
            if overlay_sub0:
                r_sub0 = T[(T['model'] == c['name']) & (T['metric'] == f'{metric}_sub0')]
                if len(r_sub0) and np.isfinite(r_sub0.iloc[0]['value']):
                    val_sub0 = float(r_sub0.iloc[0]['value'])
                    ax.plot([x - dash_hw, x + dash_hw], [val_sub0, val_sub0], color='#111111', lw=2.2, zorder=2.2, solid_capstyle='butt')
            ax.bar(x, r.value, 0.68, color=c['color'], alpha=0.88 if overlay_sub0 else 0.92, edgecolor='black', lw=0.75, zorder=3)
            ax.errorbar(x, r.value, yerr=[[max(r.value - r.lo, 0)], [max(r.hi - r.value, 0)]], fmt='none', ecolor=style.RING, elinewidth=1.25, capsize=2.3, zorder=5)
            y_txt = max(r.hi, r.value, val_sub0 if np.isfinite(val_sub0) else 0.0, 0.0) + top
            ax.text(x, y_txt, f'{r.value:.2f}', ha='center', va='bottom', fontsize=fs_val, rotation=90, zorder=8, bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.3))
        if metric == 'naive_rho':
            handles = []
            if overlay_sub0:
                handles.append(Line2D([0], [0], color='#111111', lw=2.2, label=r'$\Delta G_{\mathrm{add}} > 0$'))
            r_ctrl = T[(T['model'] == '−dG_add') & (T['metric'] == 'naive_rho')]
            if len(r_ctrl) and np.isfinite(r_ctrl.iloc[0]['value']):
                handles.append(Line2D([0], [0], color='#c0392b', ls=':', lw=1.8, label=r'$-\Delta G_{\mathrm{add}}$'))
            if handles:
                ax.legend(handles=handles, loc='upper right', fontsize=8.4 if compact_fonts else 9.5, framealpha=0.90, handlelength=1.5, borderpad=0.35)
        ax.set_xticks(xs)
        ax.set_xticklabels([c['label'] for c in cols], fontsize=fs_xt, rotation=90, ha='center', va='top')
        ax.tick_params(axis='y', labelsize=9.8 if compact_fonts else 11.5)
        if idx == 0:
            ax.set_ylabel('level metric (higher is better)', fontsize=10.5 if compact_fonts else 13.0)
        ax.set_ylim(*ylim)
        is_cell_cmp = all(m.startswith('cell_') for m, _ in levels)
        ax.set_yticks(np.arange(0, 0.55, 0.1) if is_cell_cmp else np.arange(0, 0.81, 0.2))
        ax.axhline(0, color='black', lw=0.8, zorder=2.5)
        ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax.set_xlim(xs[0] - 0.68, xs[-1] + 0.68)
        for i, (cat, (x0, x1)) in enumerate(spans.items()):
            if i % 2:
                ax.axvspan(x0 - 0.85, x1 + 0.85, color='#000000', alpha=0.045, lw=0, zorder=0)
            tr = ax.get_xaxis_transform()
            ax.plot([x0 - 0.38, x1 + 0.38], [1.015, 1.015], transform=tr, clip_on=False, color='#444444', lw=1.1)
            ax.text((x0 + x1) / 2, 1.028, SHORT_CATS[cat], transform=tr, ha='center', va='bottom', fontsize=8.0 if compact_fonts else 8.6, fontweight='bold', color='#333333')
        ax.set_title(level_title, fontsize=fs_ttl, fontweight='bold', pad=22 if compact_fonts else 26)


def hier_entries_deployed_compact() -> list[tuple[str, str, str, str]]:
    """Clean 9-model roster for horizontal Figure 2 d-h bars (epistasis strategy detailed in caption)."""
    return [
        _hier_entry('ProSST', 'ProSST', 'ProSST'),
        _hier_entry('ProteinMPNN', 'ProteinMPNN', 'ProteinMPNN'),
        _hier_entry('ESM3-small-open', 'ESM3-small-open', 'ESM3-small-open'),
        _hier_entry(P0_EPI_NAME, 'ESM-MSR', 'ESM-MSR'),
        _hier_entry('ME stage 2', 'MutateEverything', 'Mutate Everything'),
        _hier_entry('ThermoMPNN-D', 'ThermoMPNN', 'ThermoMPNN'),
        _hier_entry('SPURS multi', 'SPURS', 'SPURS'),
        _hier_entry('GeoDDG-3D', 'GeoDDG-3D', 'GeoDDG-3D'),
        _hier_entry('Rosetta', 'Rosetta', 'Rosetta'),
    ]


def _draw_hierarchy_axes_horizontal(
    axes,
    T: pd.DataFrame,
    model_entries: list[tuple[str, str, str, str]],
    levels: list[tuple[str, str]],
    overlay_sub0: bool = True,
    yt_fontsize: float = 13.2,
    val_fontsize: float = 13.2,
    ttl_fontsize: float = 13.8,
    annotate_values: bool = False,
    show_titles: bool = False,
    transparent_bg: bool = True,
    legend_in_header: bool = True,
    legend_fontsize: float | None = None,
    legend_bbox: tuple[float, float] | None = None,
    legend_loc: str | None = None,
    group_gap: float = 1.18,
    xt_fontsize: float | None = None,
    xlab_fontsize: float | None = None,
    cat_fontsize: float | None = None,
) -> None:
    """Draw the 4-level domain-grouped epistasis hierarchy as stacked horizontal bar rows (for unified subfigures d-h)."""
    cols = [dict(name=n, cat=c, color=col, label=lab) for n, c, col, lab in model_entries if (T['model'] == n).any()]
    ys, spans = style.layout_grouped_columns(cols, gap=group_gap)
    metric_names = [m for m, _ in levels] + ([f'{m}_sub0' for m, _ in levels] if overlay_sub0 else [])
    sub_T = T[T['metric'].isin(metric_names) & T['model'].isin([c['name'] for c in cols])]
    lo_ = float(np.nanmin(sub_T[['lo', 'value']].to_numpy()))
    hi_ = float(np.nanmax(sub_T[['hi', 'value']].to_numpy()))
    r_ctrl_all = T[(T['model'] == '−dG_add') & (T['metric'] == 'naive_rho')]
    if len(r_ctrl_all) and np.isfinite(r_ctrl_all.iloc[0]['value']):
        hi_ = max(hi_, float(r_ctrl_all.iloc[0]['value']))
    xlim = (min(-0.05, lo_ - 0.03), max(1.02 if annotate_values else 0.65, hi_ + (0.18 if annotate_values else 0.04)))
    x_pad = 0.022 * (xlim[1] - xlim[0])
    dash_hw = 0.44
    level_colors = ['#0f172a', '#1d4ed8', '#047857', '#6d28d9']
    horiz_cats = {'zeroshot': '0-shot', 'transfer': 'Transfer', 'supervised': 'Sup.'}

    for idx, (ax, (metric, level_title)) in enumerate(zip(axes, levels)):
        if transparent_bg:
            ax.patch.set_alpha(0.0)
        if metric == 'naive_rho':
            r_ctrl = T[(T['model'] == '−dG_add') & (T['metric'] == 'naive_rho')]
            if len(r_ctrl) and np.isfinite(r_ctrl.iloc[0]['value']):
                ax.axvline(float(r_ctrl.iloc[0]['value']), color='#c0392b', ls=':', lw=2.0, zorder=2.6)
        for c, y in zip(cols, ys):
            r = T[(T['model'] == c['name']) & (T['metric'] == metric)].iloc[0]
            val_sub0 = np.nan
            if overlay_sub0:
                r_sub0 = T[(T['model'] == c['name']) & (T['metric'] == f'{metric}_sub0')]
                if len(r_sub0) and np.isfinite(r_sub0.iloc[0]['value']):
                    val_sub0 = float(r_sub0.iloc[0]['value'])
                    ax.plot([val_sub0, val_sub0], [y - dash_hw, y + dash_hw], color='#111111', lw=2.3, zorder=4.2, solid_capstyle='butt')
            ax.barh(y, r.value, height=0.68, color=c['color'], alpha=0.88 if overlay_sub0 else 0.92, edgecolor='black', lw=0.75, zorder=3)
            ax.errorbar(r.value, y, xerr=[[max(r.value - r.lo, 0)], [max(r.hi - r.value, 0)]], fmt='none', ecolor=style.RING, elinewidth=1.25, capsize=2.2, zorder=5)
            if annotate_values:
                x_txt = max(r.hi, r.value, val_sub0 if np.isfinite(val_sub0) else 0.0, 0.0) + x_pad
                ax.text(
                    x_txt, y, f'{r.value:.2f}',
                    ha='left', va='center', fontsize=val_fontsize, zorder=8,
                    bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.25),
                )
        if metric == 'naive_rho':
            handles = []
            if overlay_sub0:
                handles.append(Line2D([0], [0], color='#111111', marker='|', markersize=10, markeredgewidth=2.3, ls='None', label=r'$\Delta G_{\mathrm{add}} > 0$'))
            r_ctrl = T[(T['model'] == '−dG_add') & (T['metric'] == 'naive_rho')]
            if len(r_ctrl) and np.isfinite(r_ctrl.iloc[0]['value']):
                handles.append(Line2D([0], [0], color='#c0392b', ls=':', lw=2.0, label=r'$-\Delta G_{\mathrm{add}}$'))
            if handles:
                leg_fs = yt_fontsize if legend_fontsize is None else legend_fontsize
                if legend_bbox is not None:
                    ax.legend(
                        handles=handles, loc=legend_loc or 'upper right', bbox_to_anchor=legend_bbox,
                        ncol=1, fontsize=leg_fs, frameon=True,
                        facecolor='white', framealpha=0.95, edgecolor='#cbd5e1',
                        handlelength=1.05, handletextpad=0.32, borderpad=0.28, labelspacing=0.26,
                    )
                elif legend_in_header:
                    ax.legend(
                        handles=handles, loc='upper left', bbox_to_anchor=(1.14, 0.99),
                        ncol=1, fontsize=leg_fs, frameon=True,
                        facecolor='white', framealpha=0.95, edgecolor='#cbd5e1',
                        handlelength=1.1, handletextpad=0.35, borderpad=0.32, labelspacing=0.28,
                    )
                else:
                    ax.legend(
                        handles=handles, loc='lower right', bbox_to_anchor=(0.995, 0.015),
                        ncol=1, fontsize=leg_fs, frameon=True, facecolor='white', framealpha=0.95,
                        edgecolor='#cbd5e1', handlelength=0.95, handletextpad=0.28, borderpad=0.22, labelspacing=0.20,
                    )
        ax.set_yticks(ys)
        ax.set_yticklabels([c['label'] for c in cols], fontsize=yt_fontsize, ha='right', va='center')
        ax.set_ylim(ys[-1] + 0.62, ys[0] - 0.62)  # inverted: canonical top -> bottom
        ax.set_xlim(*xlim)
        if xlim[0] < -0.32:
            ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
            ax.set_xticklabels(['−0.4', '', '0', '', '0.4', '', '0.8'])
        elif xlim[0] < -0.15:
            ticks = [t for t in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8) if xlim[0] - 1e-6 <= t <= xlim[1] + 1e-6]
            ax.set_xticks(ticks)
            ax.set_xticklabels(['0' if t == 0 else f'{t:g}'.replace('-', '−') for t in ticks])
        else:
            ticks = [t for t in (0.0, 0.2, 0.4, 0.6, 0.8) if xlim[0] - 1e-6 <= t <= xlim[1] + 1e-6]
            ax.set_xticks(ticks)
            ax.set_xticklabels(['0' if t == 0 else f'{t:g}' for t in ticks])
        xt_fs = (yt_fontsize + 1.2) if xt_fontsize is None else xt_fontsize
        xlab_fs = (yt_fontsize + 2.4) if xlab_fontsize is None else xlab_fontsize
        cat_fs = (yt_fontsize + 0.3) if cat_fontsize is None else cat_fontsize
        ax.tick_params(axis='x', labelsize=xt_fs, labelbottom=(idx == len(levels) - 1))
        if idx == len(levels) - 1:
            ax.set_xlabel("Mean per-domain Spearman's ρ", fontsize=xlab_fs, labelpad=4)
        ax.axvline(0, color='black', lw=0.9, zorder=2.5)
        ax.grid(axis='x', color=style.GRID, lw=0.6, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        band_pad = min(0.76, 0.50 + 0.26 * (group_gap / 1.18))
        for i, (cat, (y0, y1)) in enumerate(spans.items()):
            if i % 2:
                ax.axhspan(y0 - band_pad, y1 + band_pad, color='#000000', alpha=0.045, lw=0, zorder=0)
            tr = ax.get_yaxis_transform()
            ax.plot([1.012, 1.012], [y0 - 0.34, y1 + 0.34], transform=tr, clip_on=False, color='#444444', lw=1.2)
            ax.text(
                1.028, (y0 + y1) / 2, horiz_cats[cat],
                transform=tr, ha='left', va='center', rotation=-90,
                fontsize=cat_fs, fontweight='bold', color='#333333',
            )
        if show_titles:
            ax.set_title(
                f'{idx + 1}. {level_title}',
                loc='left', fontsize=ttl_fontsize, fontweight='bold',
                color=level_colors[idx % len(level_colors)], pad=5,
            )


def _draw_hierarchy_figure(T: pd.DataFrame, split_lbl: str, out_stem, model_entries: list, levels: list, foot: list[str], title_desc: str = 'epistasis predicted level by level', overlay_sub0: bool = False, panel_letter: str | None = None) -> None:
    nd, nn = int(T['n_domains'].iloc[0]), int(T['n_doubles'].iloc[0])
    fig_w = 17.6 if len(levels) == 5 else 14.5
    fig, axes = plt.subplots(1, len(levels), figsize=(fig_w, 6.0), sharey=True)
    _draw_hierarchy_axes(axes, T, model_entries, levels, overlay_sub0=overlay_sub0)
    if panel_letter is None:
        t_word = 'Test' if split_lbl == 'test' else 'Validation'
        fig.suptitle(
            f'{t_word}: {title_desc}, {nn:,} doubles with both singles measured in {nd} domains (B = {int(T["B"].iloc[0]):,})',
            x=0.012, ha='left', fontsize=13.4, y=0.955 if len(levels) == 4 else 0.92,
        )
        fig.tight_layout(rect=(0, 0.12, 1, 0.90))
        fig.text(0.012, -0.04, '\n'.join(foot), fontsize=9.0, va='top', ha='left', color='#444444')
    else:
        fig.tight_layout(rect=(0.012, 0, 1, 0.985))
        fig.text(0.004, 0.995, panel_letter, fontsize=15, fontweight='bold', va='top', ha='left')
    style.save(fig, out_stem)


def _slice_paired_tests(T_df: pd.DataFrame, reps: np.ndarray, models_list: list[str], metric_names: list[str], ref_model: str) -> pd.DataFrame:
    """Compute paired domain-bootstrap tests using exact point[i0] - point[i] delta (fixing legacy 11n bug!)."""
    i0 = models_list.index(ref_model)
    pt_lookup = {(r.model, r.metric): float(r.value) for r in T_df.itertuples()}
    rows = []
    for m in ('cell_rank', 'cell_mag_pooled', 'line_rho', 'beyond_rho', 'naive_rho'):
        if m not in metric_names:
            continue
        j = metric_names.index(m)
        grp = []
        for i, name in enumerate(models_list):
            if i == i0 or name == '−dG_add':
                continue
            d = reps[:, i0, j] - reps[:, i, j]
            d = d[np.isfinite(d)]
            exact_delta = pt_lookup[(ref_model, m)] - pt_lookup[(name, m)]
            grp.append(dict(
                metric=m, other=name, delta=exact_delta,
                lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                p_one=boot_pvalue(d, null=0.0, alternative='greater'),
                p_two=boot_pvalue(d, null=0.0, alternative='two-sided'),
                B=len(d),
            ))
        p_adj = bonferroni([g['p_one'] for g in grp])
        for g, pa in zip(grp, p_adj):
            g['p_one_bonf'] = float(pa)
        rows.extend(grp)
    return pd.DataFrame(rows)


_FAST_EPI_STATE: dict = {}


def _rank1d_fast(x: np.ndarray) -> np.ndarray:
    """Exact 1D average-tie rankdata (0-based; shift cancels on mean-centering) for finite float64 arrays."""
    n = x.shape[0]
    order = np.argsort(x, kind='quicksort')
    sx = x[order]
    r = np.empty(n, dtype=np.float64)
    if n <= 1 or not np.any(sx[1:] == sx[:-1]):
        r[order] = np.arange(n, dtype=np.float64)
        return r
    neq = np.empty(n + 1, dtype=bool)
    neq[0] = True
    neq[n] = True
    neq[1:n] = sx[1:] != sx[:-1]
    idx = np.flatnonzero(neq)
    avg = 0.5 * (idx[:-1] + idx[1:] - 1.0)
    r[order] = np.repeat(avg, np.diff(idx))
    return r


def _weighted_rank1d_fast(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact average-tie ranks of ``np.repeat(x, w)`` evaluated once per unique element of ``x`` (finite, ``w > 0``)."""
    n = x.shape[0]
    order = np.argsort(x, kind='quicksort')
    sx = x[order]
    sw = w[order]
    cs = np.cumsum(sw)
    if n <= 1 or not np.any(sx[1:] == sx[:-1]):
        avg_s = cs - 0.5 * (sw - 1.0)
    else:
        neq = np.empty(n + 1, dtype=bool)
        neq[0] = True
        neq[n] = True
        neq[1:n] = sx[1:] != sx[:-1]
        idx = np.flatnonzero(neq)
        g_end = cs[idx[1:] - 1]
        g_start = np.empty_like(g_end)
        g_start[0] = 0.0
        g_start[1:] = g_end[:-1]
        g_avg = 0.5 * (g_start + g_end + 1.0)
        avg_s = np.repeat(g_avg, np.diff(idx))
    r = np.empty(n, dtype=np.float64)
    r[order] = avg_s
    return r


def _presort_spec(x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Precompute sort order and tie-group boundaries (None if strictly unique) for zero-sort weighted ranking."""
    order = np.argsort(x, kind='quicksort')
    sx = x[order]
    n = sx.shape[0]
    if n <= 1 or not np.any(sx[1:] == sx[:-1]):
        return order, None
    neq = np.empty(n + 1, dtype=bool)
    neq[0] = True
    neq[n] = True
    neq[1:n] = sx[1:] != sx[:-1]
    return order, np.flatnonzero(neq)


def _weighted_rank_presorted(order: np.ndarray, tie_idx: np.ndarray | None, w: np.ndarray) -> np.ndarray:
    """Zero-sort exact average-tie weighted ranks using precomputed ``(order, tie_idx)`` (zeros allowed in ``w``)."""
    sw = w[order]
    cs = np.cumsum(sw)
    if tie_idx is None:
        avg_s = cs - 0.5 * (sw - 1.0)
    else:
        g_end = cs[tie_idx[1:] - 1]
        g_start = np.empty_like(g_end)
        g_start[0] = 0.0
        g_start[1:] = g_end[:-1]
        g_avg = 0.5 * (g_start + g_end + 1.0)
        avg_s = np.repeat(g_avg, np.diff(tie_idx))
    r = np.empty(order.shape[0], dtype=np.float64)
    r[order] = avg_s
    return r


def _fast_rho(a, b, min_n: int = 3) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < min_n:
        return E.NAN
    ao, bo = a[ok], b[ok]
    if np.ptp(bo) < 1e-12:
        return E.NAN
    if np.std(ao) < E.FLAT:
        return 0.0
    ra = _rank1d_fast(ao)
    rb = _rank1d_fast(bo)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
    return float(np.dot(ra, rb) / den) if den > 0.0 else E.NAN


def _fast_rho_finite_with_cached_b(a: np.ndarray, rb_c: np.ndarray, rb_norm: float) -> float:
    """Fast exact Spearman's rho for finite 1D ``a`` against pre-centered, pre-normed rank vector ``rb_c``."""
    if rb_norm <= 0.0:
        return E.NAN
    if float(np.std(a)) < E.FLAT:
        return 0.0
    ra = _rank1d_fast(a)
    ra -= ra.mean()
    ra_norm = float(np.sqrt(np.dot(ra, ra)))
    if ra_norm <= 0.0:
        return E.NAN
    return float(np.dot(ra, rb_c) / (ra_norm * rb_norm))


def _weighted_rho_fast(a: np.ndarray, b: np.ndarray, w: np.ndarray, min_n: int = 3, *, rb_pre: tuple[np.ndarray, float] | None = None) -> float:
    """Exact Spearman's rho of ``np.repeat(a, w)`` vs ``np.repeat(b, w)`` for integer weights ``w >= 0``."""
    ok = (w > 0) & np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return E.NAN
    wo = w[ok].astype(np.float64, copy=False)
    w_tot = float(wo.sum())
    if w_tot < min_n:
        return E.NAN
    ao = a[ok]
    bo = b[ok]
    if float(bo.max() - bo.min()) < 1e-12:
        return E.NAN
    mu_a = float(np.dot(wo, ao) / w_tot)
    var_a = float(np.dot(wo, (ao - mu_a) ** 2) / w_tot)
    if var_a < E.FLAT * E.FLAT:
        return 0.0
    mean_r = 0.5 * (w_tot + 1.0)
    ra = _weighted_rank1d_fast(ao, wo) - mean_r
    w_ra = wo * ra
    ra_ss = float(np.dot(w_ra, ra))
    if ra_ss <= 0.0:
        return E.NAN
    if rb_pre is not None and ok.all():
        rb, rb_ss = rb_pre
    else:
        rb = _weighted_rank1d_fast(bo, wo) - mean_r
        rb_ss = float(np.dot(wo * rb, rb))
    if rb_ss <= 0.0:
        return E.NAN
    return float(np.dot(w_ra, rb) / np.sqrt(ra_ss * rb_ss))


def _smooth_eval_at(x_fit: np.ndarray, v_fit: np.ndarray, x_eval: np.ndarray, nbins: int = E.SMOOTH_BINS) -> np.ndarray:
    out = np.full(len(x_eval), np.nan)
    ok = np.isfinite(x_fit) & np.isfinite(v_fit)
    n_ok = int(ok.sum())
    if n_ok < 2 * nbins:
        nbins = max(1, n_ok // 2)
    if n_ok < 2:
        return out
    xo, vo = x_fit[ok], v_fit[ok]
    qs = np.quantile(xo, np.linspace(0, 1, nbins + 1))
    bidx = np.clip(np.searchsorted(qs, xo, side='right') - 1, 0, nbins - 1)
    cnts = np.bincount(bidx, minlength=nbins)
    ne = cnts > 0
    cx = np.bincount(bidx, weights=xo, minlength=nbins)[ne] / cnts[ne]
    cv = np.bincount(bidx, weights=vo, minlength=nbins)[ne] / cnts[ne]
    o = np.argsort(cx)
    cx, cv = cx[o], cv[o]
    fin = np.isfinite(x_eval)
    xe = x_eval[fin]
    ye = np.interp(xe, cx, cv)
    if len(cx) >= 2:
        lo, hi = xe < cx[0], xe > cx[-1]
        ye[lo] = cv[0] + (xe[lo] - cx[0]) * (cv[1] - cv[0]) / max(cx[1] - cx[0], 1e-12)
        ye[hi] = cv[-1] + (xe[hi] - cx[-1]) * (cv[-1] - cv[-2]) / max(cx[-1] - cx[-2], 1e-12)
    out[fin] = ye
    return out


def _dc_pruned(X: np.ndarray, mask: np.ndarray, n_iter: int = 8) -> np.ndarray:
    mask_f = mask.astype(np.float64)
    r_cnt = mask_f.sum(axis=1, keepdims=True)
    c_cnt = mask_f.sum(axis=0, keepdims=True)
    inv_r = np.where(r_cnt > 0.0, 1.0 / np.maximum(r_cnt, 1.0), 0.0)
    inv_c = np.where(c_cnt > 0.0, 1.0 / np.maximum(c_cnt, 1.0), 0.0)
    Y = np.where(mask, X, 0.0)
    for _ in range(n_iter):
        Y -= (Y.sum(axis=1, keepdims=True) * inv_r) * mask_f
        Y -= (Y.sum(axis=0, keepdims=True) * inv_c) * mask_f
    return Y[mask]


def _pack_dc_batch(items: list[tuple[int, np.ndarray, np.ndarray]]) -> dict | None:
    """Pack per-matrix ``(li, sub_M, sub_mask)`` specs into one contiguous ``(M, R_max, C_max)`` tensor."""
    if not items:
        return None
    m = len(items)
    r_max = max(sm.shape[0] for _, _, sm in items)
    c_max = max(sm.shape[1] for _, _, sm in items)
    sub_M = np.zeros((m, r_max, c_max), dtype=np.int32)
    mask = np.zeros((m, r_max, c_max), dtype=bool)
    libs = np.empty(m, dtype=np.int32)
    ks = np.empty(m, dtype=np.int32)
    for i, (li, sM, sm) in enumerate(items):
        r, c = sm.shape
        sub_M[i, :r, :c] = sM
        mask[i, :r, :c] = sm
        libs[i] = li
        ks[i] = int(sm.sum())
    mask_f = mask.astype(np.float64)
    r_cnt = mask_f.sum(axis=2, keepdims=True)
    c_cnt = mask_f.sum(axis=1, keepdims=True)
    inv_r = np.where(r_cnt > 0.0, 1.0 / np.maximum(r_cnt, 1.0), 0.0)
    inv_c = np.where(c_cnt > 0.0, 1.0 / np.maximum(c_cnt, 1.0), 0.0)
    return dict(sub_M=sub_M, mask=mask, mask_f=mask_f, inv_r=inv_r, inv_c=inv_c, libs=libs, ks=ks)


def _dc_batch_eval(batch: dict, arr: np.ndarray, active: np.ndarray, n_iter: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Double-center all active matrices in one vectorized L2-cache pass; returns ``(flat_vals, splits)``."""
    sub_M = batch['sub_M'][active]
    mask = batch['mask'][active]
    mask_f = batch['mask_f'][active]
    inv_r = batch['inv_r'][active]
    inv_c = batch['inv_c'][active]
    Y = np.where(mask, arr[sub_M], 0.0)
    for _ in range(n_iter):
        Y -= (Y.sum(axis=2, keepdims=True) * inv_r) * mask_f
        Y -= (Y.sum(axis=1, keepdims=True) * inv_c) * mask_f
    ks = batch['ks'][active]
    offsets = np.empty(len(ks) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(ks, out=offsets[1:])
    return Y[mask], offsets


def _precompute_model_regime(t_reg: E.Table, head: str, libs: np.ndarray, lib_to_i: dict[int, int], with_gt0: bool) -> dict:
    add_singles = (t_reg.PA['add'] + t_reg.PB['add']) if ('add' in t_reg.PA and 'add' in t_reg.PB) else (t_reg.PA.get(head, 0.0) + t_reg.PB.get(head, 0.0))
    if head in E.WT_REFERENCED:
        ref = E.WT_REFERENCED[head]
        d_obs = (t_reg.P[ref] if ref in t_reg.P else t_reg.P[head]) - add_singles
    elif head == 'add':
        d_obs = t_reg.P['add'] - add_singles
    else:
        d_obs = t_reg.P[head] - add_singles

    d_lat, xh = E.predicted_dddg(t_reg, head)
    fin_row = np.isfinite(t_reg.dddG) & np.isfinite(t_reg.x) & np.isfinite(d_lat) & np.isfinite(xh)
    lib_idx_row = np.array([lib_to_i[int(v)] for v in t_reg.lib], dtype=np.int32)

    # Zero-sort precomputed structure for naive_rho (d_obs vs dddG never changes across bootstrap draws)
    ok_naive = np.isfinite(d_obs) & np.isfinite(t_reg.dddG)
    if int(ok_naive.sum()) >= 3:
        na_a = d_obs[ok_naive]
        na_b = t_reg.dddG[ok_naive]
        na_libs = lib_idx_row[ok_naive]
        na_ord_a, na_tie_a = _presort_spec(na_a)
        na_ord_b, na_tie_b = _presort_spec(na_b)
        naive_spec = (na_a, na_b, na_libs, na_ord_a, na_tie_a, na_ord_b, na_tie_b)
    else:
        naive_spec = None

    mats = t_reg.matrices()
    cr_libs, cr_vals = [], []
    mat_specs = []
    cell_items: list[tuple[int, np.ndarray, np.ndarray]] = []
    gt0_items: list[tuple[int, np.ndarray, np.ndarray]] = []
    for M_mat in mats:
        li = lib_to_i[int(t_reg.lib[M_mat[M_mat >= 0][0]])]
        # Rank level (cell_rank)
        Y_r, L_r = E._lay(M_mat, t_reg.y), E._lay(M_mat, t_reg.L[head])
        blk_r = E._complete_block(np.where(np.isfinite(L_r), Y_r, np.nan))
        if blk_r is not None:
            Yb, Lb = Y_r[np.ix_(*blk_r)], L_r[np.ix_(*blk_r)]
            rv = E._mean([_fast_rho(E._dc(E._colrank(B_)).ravel(), E._dc(E._colrank(A_)).ravel()) for A_, B_ in ((Yb, Lb), (Yb.T, Lb.T))])
            if np.isfinite(rv):
                cr_libs.append(li)
                cr_vals.append(rv)

        # Residual levels
        ok = M_mat >= 0
        ok_idx = M_mat[ok]
        ok_sub = ok.copy()
        ok_sub[ok] = fin_row[ok_idx]
        n_ok = int(ok_sub.sum())
        if n_ok < E.MIN_PAIR_CELLS:
            continue
        M_safe = np.where(ok_sub, M_mat, 0)
        c_cnt = ok_sub.sum(axis=0)
        r_cnt = ok_sub.sum(axis=1)
        c_keep = c_cnt >= E.MIN_LINE
        r_keep = r_cnt >= E.MIN_LINE
        mask_all = EPI._dc_nan_mask(ok_sub, min_line=3)
        if int(mask_all.sum()) >= 9:
            r_nz_a = mask_all.sum(1) > 0
            c_nz_a = mask_all.sum(0) > 0
            sub_mask_a = mask_all[np.ix_(r_nz_a, c_nz_a)]
            sub_M_a = np.where(sub_mask_a, M_mat[np.ix_(r_nz_a, c_nz_a)], 0)
            cell_items.append((li, sub_M_a, sub_mask_a))

        if with_gt0:
            X_mat = E._lay(M_mat, t_reg.x)
            mask_u = EPI._dc_nan_mask(ok_sub & (X_mat > 0.0), min_line=3)
            if int(mask_u.sum()) >= 9:
                r_nz = mask_u.sum(1) > 0
                c_nz = mask_u.sum(0) > 0
                sub_mask = mask_u[np.ix_(r_nz, c_nz)]
                sub_M = np.where(sub_mask, M_mat[np.ix_(r_nz, c_nz)], 0)
                gt0_items.append((li, sub_M, sub_mask))

        mat_specs.append((li, M_safe, ok_sub, n_ok, c_cnt[c_keep].astype(np.float64), c_keep, r_cnt[r_keep].astype(np.float64), r_keep))

    return dict(
        d_obs=d_obs,
        d_lat=d_lat,
        xh=xh,
        fin_sig=fin_row.tobytes(),
        lib_idx_row=lib_idx_row,
        naive_spec=naive_spec,
        cr_libs=np.asarray(cr_libs, dtype=int),
        cr_vals=np.asarray(cr_vals, dtype=float),
        mats=mat_specs,
        cell_batch=_pack_dc_batch(cell_items),
        gt0_batch=_pack_dc_batch(gt0_items) if with_gt0 else None,
    )


def _eval_naive_presorted(naive_spec: tuple | None, counts: np.ndarray) -> float:
    if naive_spec is None:
        return E.NAN
    na_a, na_b, na_libs, ord_a, tie_a, ord_b, tie_b = naive_spec
    w = counts[na_libs].astype(np.float64)
    w_tot = float(w.sum())
    if w_tot < 3.0:
        return E.NAN
    nz = w > 0.0
    bo = na_b[nz]
    if float(bo.max() - bo.min()) < 1e-12:
        return E.NAN
    ao = na_a[nz]
    wo = w[nz]
    mu_a = float(np.dot(wo, ao) / w_tot)
    if float(np.dot(wo, (ao - mu_a) ** 2) / w_tot) < E.FLAT * E.FLAT:
        return 0.0
    mean_r = 0.5 * (w_tot + 1.0)
    ra = _weighted_rank_presorted(ord_a, tie_a, w) - mean_r
    rb = _weighted_rank_presorted(ord_b, tie_b, w) - mean_r
    w_ra = w * ra
    ra_ss = float(np.dot(w_ra, ra))
    rb_ss = float(np.dot(w * rb, rb))
    den = float(np.sqrt(ra_ss * rb_ss))
    return float(np.dot(w_ra, rb) / den) if den > 0.0 else E.NAN


def _get_or_build_rm_draw_cache(
    rm_cache: dict,
    reg_name: str,
    spec: dict,
    counts: np.ndarray,
    rm_reg: np.ndarray,
    with_gt0: bool,
) -> dict:
    """Compute measured-residual decompositions once per (draw, regime, finite-row mask) and share across all model-seeds."""
    ck = (reg_name, spec['fin_sig'])
    hit = rm_cache.get(ck)
    if hit is not None:
        return hit

    pm_vals, pm_w = [], []
    lm_chunks, lm_w_chunks = [], []
    for li, M_safe, ok_sub, n_ok, c_cnt_k, c_keep, r_cnt_k, r_keep in spec['mats']:
        c = int(counts[li])
        if c <= 0:
            continue
        Rm_z = np.where(ok_sub, rm_reg[M_safe], 0.0)
        mm = float(Rm_z.sum() / n_ok)
        pm_vals.append(mm)
        pm_w.append(c)
        if c_keep.any():
            lm0 = Rm_z.sum(axis=0)[c_keep] / c_cnt_k - mm
        else:
            lm0 = None
        if r_keep.any():
            lm1 = Rm_z.sum(axis=1)[r_keep] / r_cnt_k - mm
        else:
            lm1 = None
        if lm0 is not None and lm1 is not None:
            lm_one = np.concatenate([lm0, lm1])
        elif lm0 is not None:
            lm_one = lm0
        elif lm1 is not None:
            lm_one = lm1
        else:
            lm_one = None
        if lm_one is not None and len(lm_one):
            lm_chunks.append(lm_one)
            lm_w_chunks.append(np.full(len(lm_one), c, dtype=np.float64))

    pm_arr = np.asarray(pm_vals, dtype=np.float64)
    pm_w_arr = np.asarray(pm_w, dtype=np.float64)
    lm_arr = np.concatenate(lm_chunks) if lm_chunks else None
    lm_w_arr = np.concatenate(lm_w_chunks) if lm_w_chunks else None

    cell_rm = None
    cb = spec['cell_batch']
    if cb is not None:
        active_c = counts[cb['libs']] > 0
        if active_c.any():
            dc_flat, offs = _dc_batch_eval(cb, rm_reg, active_c)
            c_libs_act = counts[cb['libs'][active_c]]
            rb_list = []
            for j in range(len(c_libs_act)):
                sl = dc_flat[offs[j]:offs[j + 1]]
                if float(sl.max() - sl.min()) < 1e-12:
                    rb_list.append((None, 0.0))
                else:
                    rb = _rank1d_fast(sl)
                    rb -= rb.mean()
                    rb_list.append((rb, float(np.sqrt(np.dot(rb, rb)))))
            w_flat = np.repeat(c_libs_act.astype(np.float64), np.diff(offs))
            cell_rm = (active_c, dc_flat, offs, c_libs_act, rb_list, w_flat)

    gt0_rm = None
    gb = spec['gt0_batch']
    if with_gt0 and gb is not None:
        active_g = counts[gb['libs']] > 0
        if active_g.any():
            dc_flat_g, offs_g = _dc_batch_eval(gb, rm_reg, active_g)
            g_libs_act = counts[gb['libs'][active_g]]
            rb_list_g = []
            for j in range(len(g_libs_act)):
                sl = dc_flat_g[offs_g[j]:offs_g[j + 1]]
                if float(sl.max() - sl.min()) < 1e-12:
                    rb_list_g.append((None, 0.0))
                else:
                    rb = _rank1d_fast(sl)
                    rb -= rb.mean()
                    rb_list_g.append((rb, float(np.sqrt(np.dot(rb, rb)))))
            gt0_rm = (active_g, offs_g, g_libs_act, rb_list_g)

    entry = dict(
        pm_arr=pm_arr,
        pm_w_arr=pm_w_arr,
        lm_arr=lm_arr,
        lm_w_arr=lm_w_arr,
        cell_rm=cell_rm,
        gt0_rm=gt0_rm,
    )
    rm_cache[ck] = entry
    return entry


def _eval_model_regime_draw(
    spec: dict,
    counts: np.ndarray,
    idx_reg: np.ndarray,
    x_reg: np.ndarray,
    dddG_reg: np.ndarray,
    rm_reg: np.ndarray,
    with_gt0: bool,
    *,
    reg_name: str = 'all',
    rm_cache: dict | None = None,
) -> dict[str, float]:
    if len(idx_reg) == 0:
        keys = ('naive_rho', 'beyond_rho', 'pair_rho', 'line_rho', 'cell_rank', 'cell_mag', 'cell_mag_pooled') + (('cell_mag_gt0',) if with_gt0 else ())
        return {k: E.NAN for k in keys}

    d_lat, xh = spec['d_lat'], spec['xh']
    n_rho = _eval_naive_presorted(spec['naive_spec'], counts)

    d_cloned = d_lat[idx_reg]
    fin_d = np.isfinite(d_cloned)
    if (not fin_d.any()) or np.nanstd(d_cloned) < E.FLAT:
        rp_reg = np.where(np.isfinite(d_lat), 0.0, np.nan)
        dp_cell = rp_reg
    else:
        rp_reg = d_lat - _smooth_eval_at(xh[idx_reg], d_cloned, xh)
        dp_cell = d_lat

    w_row = counts[spec['lib_idx_row']]
    b_rho = _weighted_rho_fast(rp_reg, rm_reg, w_row)

    # cell_rank weighted over cloned domains
    cr_libs, cr_vals = spec['cr_libs'], spec['cr_vals']
    if len(cr_vals):
        w_cr = counts[cr_libs]
        tot_cr = int(w_cr.sum())
        c_rank = float(np.dot(w_cr, cr_vals) / tot_cr) if tot_cr > 0 else E.NAN
    else:
        c_rank = E.NAN

    both_ok = np.isfinite(rm_reg).any() and np.isfinite(rp_reg).any()
    p_rho = l_rho = c_mag = c_mag_pool = E.NAN
    gt0_val = E.NAN

    if both_ok:
        if rm_cache is None:
            rm_cache = {}
        rm_d = _get_or_build_rm_draw_cache(rm_cache, reg_name, spec, counts, rm_reg, with_gt0)

        pp_vals = []
        lp_chunks = []
        for li, M_safe, ok_sub, n_ok, c_cnt_k, c_keep, r_cnt_k, r_keep in spec['mats']:
            c = int(counts[li])
            if c <= 0:
                continue
            Rp_z = np.where(ok_sub, rp_reg[M_safe], 0.0)
            mp = float(Rp_z.sum() / n_ok)
            pp_vals.append(mp)
            if c_keep.any():
                lp0 = Rp_z.sum(axis=0)[c_keep] / c_cnt_k - mp
            else:
                lp0 = None
            if r_keep.any():
                lp1 = Rp_z.sum(axis=1)[r_keep] / r_cnt_k - mp
            else:
                lp1 = None
            if lp0 is not None and lp1 is not None:
                lp_one = np.concatenate([lp0, lp1])
            elif lp0 is not None:
                lp_one = lp0
            elif lp1 is not None:
                lp_one = lp1
            else:
                lp_one = None
            if lp_one is not None and len(lp_one):
                lp_chunks.append(lp_one)

        if pp_vals:
            pm_arr = rm_d['pm_arr']
            pm_w_arr = rm_d['pm_w_arr']
            if float(pm_w_arr.sum()) >= E.MIN_PAIRS:
                p_rho = _weighted_rho_fast(np.asarray(pp_vals, dtype=np.float64), pm_arr, pm_w_arr, min_n=E.MIN_PAIRS)
        if lp_chunks and rm_d['lm_arr'] is not None:
            lm_w_arr = rm_d['lm_w_arr']
            if float(lm_w_arr.sum()) >= 2 * E.MIN_PAIRS:
                l_rho = _weighted_rho_fast(np.concatenate(lp_chunks), rm_d['lm_arr'], lm_w_arr, min_n=2 * E.MIN_PAIRS)

        cell_rm = rm_d['cell_rm']
        if cell_rm is not None:
            active_c, dc_rm_flat, offs_c, c_libs_act, rb_list_c, w_flat_c = cell_rm
            dc_rp_flat, _ = _dc_batch_eval(spec['cell_batch'], dp_cell, active_c)
            cm_num, cm_den = 0.0, 0
            for j, c_val in enumerate(c_libs_act):
                rb_c, rb_n = rb_list_c[j]
                if rb_c is None:
                    continue
                rv_c = _fast_rho_finite_with_cached_b(dc_rp_flat[offs_c[j]:offs_c[j + 1]], rb_c, rb_n)
                if np.isfinite(rv_c):
                    cm_num += int(c_val) * rv_c
                    cm_den += int(c_val)
            if cm_den > 0:
                c_mag = cm_num / cm_den
            if float(w_flat_c.sum()) >= 9.0:
                c_mag_pool = _weighted_rho_fast(dc_rp_flat, dc_rm_flat, w_flat_c, min_n=9)

        gt0_rm = rm_d['gt0_rm']
        if with_gt0 and gt0_rm is not None:
            active_g, offs_g, g_libs_act, rb_list_g = gt0_rm
            dc_rp_g, _ = _dc_batch_eval(spec['gt0_batch'], dp_cell, active_g)
            gt0_num, gt0_den = 0.0, 0
            for j, c_val in enumerate(g_libs_act):
                rb_g, rb_ng = rb_list_g[j]
                if rb_g is None:
                    continue
                rv_u = _fast_rho_finite_with_cached_b(dc_rp_g[offs_g[j]:offs_g[j + 1]], rb_g, rb_ng)
                if np.isfinite(rv_u):
                    gt0_num += int(c_val) * rv_u
                    gt0_den += int(c_val)
            if gt0_den > 0:
                gt0_val = gt0_num / gt0_den

    res = dict(
        naive_rho=n_rho,
        beyond_rho=b_rho,
        pair_rho=p_rho,
        line_rho=l_rho,
        cell_rank=c_rank,
        cell_mag=c_mag,
        cell_mag_pooled=c_mag_pool,
    )
    if with_gt0:
        res['cell_mag_gt0'] = gt0_val
    return res


def _fast_epi_worker_draw(task) -> np.ndarray:
    counts, seed_weights_by_ns = task
    st = _FAST_EPI_STATE
    models = st['models']
    metric_names = st['metric_names']
    regimes = st['regimes']
    prep = st['prep']
    seeds_by_key = st['seeds_by_key']

    # Shared measured residuals rm_reg per regime for this domain draw
    draw_reg = {}
    for reg_name, (by_lib, x_reg, dddG_reg) in regimes.items():
        idx_l = [by_lib[li] for li, c in enumerate(counts) if c > 0 and len(by_lib[li]) for _ in range(int(c))]
        idx_reg = np.concatenate(idx_l) if idx_l else np.zeros(0, dtype=int)
        rm_reg = (dddG_reg - _smooth_eval_at(x_reg[idx_reg], dddG_reg[idx_reg], x_reg)) if len(idx_reg) >= 2 else np.full(len(x_reg), np.nan)
        draw_reg[reg_name] = (idx_reg, x_reg, dddG_reg, rm_reg)

    rm_cache: dict = {}
    eval_cache: dict[tuple[str, int, str], list[float]] = {}
    out_row = np.full((len(models), len(metric_names)), np.nan, dtype=float)
    for mi, (disp, key, head) in enumerate(models):
        s_list = seeds_by_key[key]
        ns = len(s_list)
        fam = model_family_for_seed_pairing(key or disp)
        sw = seed_weights_by_ns.get((fam, ns), seed_weights_by_ns.get(ns, np.ones(ns, dtype=float)))
        vals, weights = [], []
        for s, w_s in zip(s_list, sw):
            if w_s <= 0:
                continue
            ck = (key, s, head)
            if ck not in eval_cache:
                r_all = _eval_model_regime_draw(prep[(ck, 'all')], counts, *draw_reg['all'], with_gt0=True, reg_name='all', rm_cache=rm_cache)
                r_gt1 = _eval_model_regime_draw(prep[(ck, 'gt1')], counts, *draw_reg['gt1'], with_gt0=False, reg_name='gt1', rm_cache=rm_cache)
                r_sub0 = _eval_model_regime_draw(prep[(ck, 'sub0')], counts, *draw_reg['sub0'], with_gt0=False, reg_name='sub0', rm_cache=rm_cache)
                md = dict(r_all)
                for m_k, v_k in r_gt1.items():
                    md[f'{m_k}_gt1'] = v_k
                for m_k, v_k in r_sub0.items():
                    md[f'{m_k}_sub0'] = v_k
                eval_cache[ck] = [md[m] for m in metric_names]
            vals.append(eval_cache[ck])
            weights.append(w_s)
        if not vals:
            continue
        V = np.asarray(vals, dtype=float)
        W = np.asarray(weights, dtype=float)[:, None]
        fin = np.isfinite(V)
        with np.errstate(divide='ignore', invalid='ignore'):
            den = np.sum(np.where(fin, W, 0.0), axis=0)
            num = np.sum(np.where(fin, W * V, 0.0), axis=0)
            out_row[mi] = np.where(den > 0, num / den, np.nan)
    return out_row


def _prep_epi_spine(spine: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Parse ``Frame.spine`` mutation keys once per split for fast multi-model ``E.Table`` construction."""
    idx = np.flatnonzero(spine['use'].to_numpy(dtype=bool) if 'use' in spine else np.ones(len(spine), dtype=bool))
    code_col = 'code' if 'code' in spine else 'code_wt'
    mut_col = 'mut' if 'mut' in spine else 'mut_type'
    ddg_col = 'y' if 'y' in spine else 'ddG_ML'
    code = spine[code_col].astype(str).to_numpy()[idx]
    mut = spine[mut_col].astype(str).to_numpy()[idx]
    keys = [EPI_LIB.parse_mut_key(m, c) for m, c in zip(mut, code)]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    base = dict(
        mut_key=keys,
        subset_type=st,
        ddG=spine[ddg_col].to_numpy(dtype=float)[idx],
        dddG=spine['dddG_ML'].to_numpy(dtype=float)[idx],
        dG_wt=spine['dG_wt'].to_numpy(dtype=float)[idx],
    )
    return idx, base


def _make_epi_table_fast(idx_base: tuple[np.ndarray, dict], wt, mt, heads: tuple[str, ...] = ('epi', 'add'), wt_rev=None) -> E.Table:
    idx, base = idx_base
    wt_arr = np.asarray(wt, dtype=float)[idx]
    mt_arr = np.asarray(mt, dtype=float)[idx]
    items = dict(base, wt=wt_arr, mt=mt_arr, comb=mt_arr)
    if wt_rev is not None:
        items['wt_rev'] = np.asarray(wt_rev, dtype=float)[idx]
    return E.Table(items, None, heads=heads)


def _prep_ksh_worker(ksh: tuple[str, int, str]) -> tuple[tuple[str, int, str], list[float], dict[str, dict]]:
    key, s, head = ksh
    st = _FAST_EPI_STATE
    t_cur = st['tables'][(key, s)]
    metric_names = st['metric_names']
    libs = st['libs']
    lib_to_i = st['lib_to_i']
    reg_masks = st['reg_masks']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        pt_d = EPI_LIB.compute_epi_metrics(t_cur, head=head, extended=True)
        pt_vec = [pt_d[m] for m in metric_names]
        reg_prep = {}
        for reg_name, rmask in reg_masks.items():
            t_r = t_cur if reg_name == 'all' else EPI_LIB.subset_epi_table(t_cur, rmask)
            reg_prep[reg_name] = _precompute_model_regime(t_r, head, libs, lib_to_i, with_gt0=(reg_name == 'all'))
    return ksh, pt_vec, reg_prep


def _fast_boot_epistasis_models(
    tables_by_model_seed: dict[tuple[str, int], E.Table],
    models: list[tuple[str, str, str]],
    B: int = 1000,
    seed: int = 11,
    jobs: int = 8,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Exact vectorized per-domain epistasis hierarchy bootstrap delegating to ``EPI_LIB.boot_epistasis_models``."""
    return EPI_LIB.boot_epistasis_models(
        tables_by_model_seed, models, B=B, seed=seed, jobs=jobs, extended=True,
    )


def run_hierarchy_and_composite(
    B: int,
    split: str = 'capped',
    procs: int = 6,
    T3_df: pd.DataFrame | None = None,
    p_spearman_ser: pd.Series | None = None,
    splits: tuple[str, ...] = ('val', 'test'),
) -> None:
    out_epi = out_dir('epistasis', split=split)
    mega = (split == 'mega')
    tsu_pair = tsu_datasets(split)
    ds_map = {'val': tsu_pair[0], 'test': tsu_pair[1]}
    dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text())

    std_entries = [
        _hier_entry('ProSST', 'ProSST'),
        _hier_entry('ProteinMPNN', 'ProteinMPNN', 'ProteinMPNN Two-shot'),
        _hier_entry('ESM3-small-open', 'ESM3-small-open', 'ESM3-small-open (Indep. masking)'),
        _hier_entry(STD_EPI_NAME, 'ESM-MSR'),
        _hier_entry(STD_CTX_NAME, 'ESM-MSR', 'ESM-MSR ctx ctrl', M.VARIANT_COLOR['ESM-MSR ctx ctrl']),
        _hier_entry('ME stage 2', 'MutateEverything'),
        _hier_entry('ThermoMPNN-D', 'ThermoMPNN'),
        _hier_entry('SPURS multi', 'SPURS'),
        _hier_entry('GeoDDG-3D', 'GeoDDG-3D'),
        _hier_entry('Rosetta', 'Rosetta'),
        _hier_entry('ESM3ΔG', 'ESM3ΔG'),
    ]

    for sp_key in splits:
        fr = load_frame(ds_map[sp_key])
        sp, p = fr.spine, fr.preds
        ids = sp['id'].to_numpy(dtype=object)
        epi_sp = _prep_epi_spine(sp)
        tables_map: dict[tuple[str, int], E.Table] = {}
        models_spec: list[tuple[str, str, str]] = []

        # ESM-MSR p0 (+ ctx control on capped test if available, + masking ablations on capped test)
        have_ctx = False
        has_p1 = False
        has_p1m = False
        if not mega and sp_key == 'test':
            f_fin = load_final_frame(ds_map['test'], families=['FINAL_p0', 'FINAL_p1', 'FINAL_p1_marg'])
            revs = [_ctx_rev_for_seed(sp, 'test', s) for s in (1, 2, 3)]
            have_ctx = all(rv is not None for rv in revs)
            p0_wt = f_fin.preds['FINAL_p0:wt'] if (f_fin is not None and 'FINAL_p0:wt' in f_fin.preds) else p['msrp0:wt']
            p0_comb = f_fin.preds['FINAL_p0:comb'] if (f_fin is not None and 'FINAL_p0:comb' in f_fin.preds) else p['msrp0:comb']
            has_p1 = f_fin is not None and 'FINAL_p1:wt' in f_fin.preds and 'FINAL_p1:comb' in f_fin.preds
            has_p1m = f_fin is not None and 'FINAL_p1_marg:wt' in f_fin.preds and 'FINAL_p1_marg:comb' in f_fin.preds
            for s in (1, 2, 3):
                heads = ('epi', 'ctx', 'add') if have_ctx else ('epi', 'add')
                tables_map[('p0', s)] = _make_epi_table_fast(epi_sp, p0_wt[s - 1], p0_comb[s - 1], heads=heads, wt_rev=revs[s - 1] if have_ctx else None)
                if has_p1:
                    tables_map[('p1', s)] = _make_epi_table_fast(epi_sp, f_fin.preds['FINAL_p1:wt'][s - 1], f_fin.preds['FINAL_p1:comb'][s - 1], heads=('epi', 'add'))
                if has_p1m:
                    tables_map[('p1m', s)] = _make_epi_table_fast(epi_sp, f_fin.preds['FINAL_p1_marg:wt'][s - 1], f_fin.preds['FINAL_p1_marg:comb'][s - 1], heads=('epi', 'add'))
            models_spec.append((STD_EPI_NAME, 'p0', 'epi'))
            if have_ctx:
                models_spec.append((STD_CTX_NAME, 'p0', 'ctx'))
            if has_p1:
                models_spec.append((P1_EPI_NAME, 'p1', 'epi'))
            if has_p1m:
                models_spec.append((P1M_EPI_NAME, 'p1m', 'epi'))
        else:
            for s in (1, 2, 3):
                tables_map[('p0', s)] = _make_epi_table_fast(epi_sp, p['msrp0:wt'][s - 1], p['msrp0:comb'][s - 1], heads=('epi', 'add'))
            models_spec.append((STD_EPI_NAME, 'p0', 'epi'))

        # Plain baselines (deployed dual_AB - single_add: ProSST uses WT singles `prosst`)
        plain = [
            ('ME stage 2', 'me2', 'me1'), ('ThermoMPNN-D', 'tmpnnd', 'tmpnn'), ('SPURS multi', 'spursm', 'spurs'),
            ('ProSST', 'prosst:comb', 'prosst'),
            ('ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:wt'), ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
            ('GeoDDG-3D', 'geoddg', 'geoddg+'), ('Rosetta', 'rosetta', 'rosetta+'), ('ESM3ΔG', 'esm3dg', 'esm3dg+'),
        ]
        if mega:
            plain = plain[:3] + [
                ('SPURS multi (trained adapter)', 'spursum', 'spursu'),
                ('ThermoMPNN-D (published)', 'tmpnndpub', 'tmpnnpub'),
            ] + plain[3:]
        for name, direct, add in plain:
            if direct not in p or add not in p:
                continue
            ns = p[direct].shape[0]
            for s in range(ns):
                tables_map[(name, s + 1)] = _make_epi_table_fast(epi_sp, p[add][min(s, p[add].shape[0] - 1)], p[direct][s], heads=('epi', 'add'))
            models_spec.append((name, name, 'epi'))

        # SPURS unfrozen on capped test (for 11n slice!)
        unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
        have_unf = (not mega and sp_key == 'test' and all((unf_dir / f'seed{sd}' / 'tsuboyama_test.csv').exists() for sd in (1, 2, 3)))
        if have_unf:
            for sd in (1, 2, 3):
                d_u = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
                s_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_single_additive'].to_numpy())
                m_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi'].to_numpy())
                tables_map[('spurs_unf', sd)] = _make_epi_table_fast(epi_sp, s_u, m_u, heads=('epi', 'add'))
            models_spec.append(('SPURS multi (unfrozen)', 'spurs_unf', 'epi'))

        # -dG_add saturation floor control
        c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
        if mega:
            lib_c = sp.groupby(sp['code'].astype(str))['dG_wt'].median()
            c_exact = np.where(np.isfinite(c_exact), c_exact, sp['code'].astype(str).map(lib_c).to_numpy(float))
        wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))
        tables_map[('neg_dg_add', 1)] = _make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
        models_spec.append(('−dG_add', 'neg_dg_add', 'epi'))

        # ONE shared domain-cloning + 3-seed bootstrap for this split!
        T_all, reps_all, metric_names = _fast_boot_epistasis_models(tables_map, models_spec, B=B, seed=11, jobs=procs)
        T_all = T_all.assign(split=sp_key)

        # Slice 1: 11d / 11b standard table & figures
        std_keep = {m[0] for m in std_entries} | {'−dG_add', 'SPURS multi (trained adapter)', 'ThermoMPNN-D (published)'}
        T_11d = T_all[T_all['model'].isin(std_keep)].copy()
        atomic_to_csv(T_11d, out_epi / f'epistasis_levels_bootstrap_{sp_key}.csv', index=False, float_format='%.5f')
        _draw_hierarchy_figure(T_11d, sp_key, out_epi / f'epistasis_levels_bars_{sp_key}', std_entries, LEVELS_MAIN, FOOT_HIER)
        _draw_hierarchy_figure(T_11d, sp_key, out_epi / f'epistasis_levels_bars_{sp_key}_cell_mag', std_entries, LEVELS_CELL_MAG, FOOT_HIER, overlay_sub0=True)
        _draw_hierarchy_figure(T_11d, sp_key, out_epi / f'epistasis_levels_bars_{sp_key}_cell_compare', std_entries, LEVELS_CELL_COMPARE, FOOT_HIER, title_desc='cell-level epistasis formulations compared')

        if mega or sp_key != 'test':
            continue

        # Slice 2 & 3 (capped test only): 11n p0 + masking supplementary figures, paired tests, main-text panel e, and NEW main composite!
        out_supp = out_dir('supplementary_figs')
        out_main = out_dir('main_text_figs')
        all_names = [m[0] for m in models_spec]

        # Build p0 slice (renaming STD_EPI_NAME -> P0_EPI_NAME and SPURS multi (unfrozen) -> SPURS multi to match 11n schema)
        spurs_src = 'SPURS multi (unfrozen)' if have_unf else 'SPURS multi'
        p0_src_names = (
            [STD_EPI_NAME]
            + ([STD_CTX_NAME] if have_ctx else [])
            + ['ME stage 2', 'ThermoMPNN-D', spurs_src, 'ProSST', 'ESM3-small-open', 'ProteinMPNN', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG', '−dG_add']
        )
        p0_src_names = [n for n in p0_src_names if n in all_names]
        p0_rename = {STD_EPI_NAME: P0_EPI_NAME, STD_CTX_NAME: P0_CTX_NAME, 'SPURS multi (unfrozen)': 'SPURS multi'}
        p0_idx = [all_names.index(n) for n in p0_src_names]
        p0_disp = [p0_rename.get(n, n) for n in p0_src_names]
        T_p0 = T_all[T_all['model'].isin(p0_src_names)].copy()
        T_p0['model'] = T_p0['model'].map(lambda x: p0_rename.get(x, x))
        reps_p0 = reps_all[:, p0_idx, :]
        atomic_to_csv(T_p0, out_supp / 'fig5_epistasis_levels_p0_bootstrap_test.csv', index=False, float_format='%.5f')
        atomic_to_csv(T_p0, out_supp / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv', index=False, float_format='%.5f')
        np.savez(out_supp / 'fig5_epistasis_levels_p0_reps_test.npz', reps=reps_p0, models=np.array(p0_disp), metrics=np.array(metric_names), B=B)
        atomic_to_csv(_slice_paired_tests(T_p0, reps_p0, p0_disp, metric_names, P0_EPI_NAME), out_supp / 'fig5_epistasis_levels_p0_paired_test.csv', index=False, float_format='%.5f')

        p0_entries = [
            _hier_entry('ProSST', 'ProSST'),
            _hier_entry('ProteinMPNN', 'ProteinMPNN', 'ProteinMPNN Two-shot'),
            _hier_entry('ESM3-small-open', 'ESM3-small-open', 'ESM3-small-open (Indep. masking)'),
            _hier_entry(P0_EPI_NAME, 'ESM-MSR'),
            _hier_entry(P0_CTX_NAME, 'ESM-MSR', 'ESM-MSR ctx ctrl', M.VARIANT_COLOR['ESM-MSR ctx ctrl']),
            _hier_entry('ME stage 2', 'MutateEverything'),
            _hier_entry('ThermoMPNN-D', 'ThermoMPNN'),
            _hier_entry('SPURS multi', 'SPURS'),
            _hier_entry('GeoDDG-3D', 'GeoDDG-3D'),
            _hier_entry('Rosetta', 'Rosetta'),
            _hier_entry('ESM3ΔG', 'ESM3ΔG'),
        ]
        # Clean 2-row a/b fig5a comparison is emitted by build_fig5a_epistasis_definitions_compare();
        # clean masking-ablation hierarchy is emitted by build_supp_figure5().
        if has_p1 and has_p1m:
            mk_src = [STD_EPI_NAME] + ([STD_CTX_NAME] if have_ctx else []) + [P1_EPI_NAME, P1M_EPI_NAME, '−dG_add']
            mk_idx = [all_names.index(n) for n in mk_src]
            mk_disp = [p0_rename.get(n, n) for n in mk_src]
            T_mk = T_all[T_all['model'].isin(mk_src)].copy()
            T_mk['model'] = T_mk['model'].map(lambda x: p0_rename.get(x, x))
            reps_mk = reps_all[:, mk_idx, :]
            atomic_to_csv(T_mk, out_supp / 'fig5_epistasis_levels_masking_bootstrap_test.csv', index=False, float_format='%.5f')
            np.savez(out_supp / 'fig5_epistasis_levels_masking_reps_test.npz', reps=reps_mk, models=np.array(mk_disp), metrics=np.array(metric_names), B=B)
            atomic_to_csv(_slice_paired_tests(T_mk, reps_mk, mk_disp, metric_names, P0_EPI_NAME), out_supp / 'fig5_epistasis_levels_masking_paired_test.csv', index=False, float_format='%.5f')
            build_supp_figure5(T_mk=T_mk)


def _build_epistasis_main_composite(out_main, fr_test, T3_df, p_spearman_ser, T_p0, p0_entries, tables_map, have_unf: bool, B: int) -> None:
    """Create unified 3-row publication composite epistasis_main_composite.{png,pdf}."""
    best, _ = best_other(fr_test)
    cols3 = pair_columns(fr_test, best)
    name_map = {'best other ddG': BEST_LABEL[best]} if best else {}

    fig = plt.figure(figsize=(17.2, 15.4))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.95, 1.25, 0.12, 0.92], hspace=0.58)

    # Row a: Double-mutant additive vs epistatic ranking + significance brackets
    ax_a = fig.add_subplot(gs[0])
    if T3_df is not None:
        style.bar_panel(
            ax_a, cols3, T3_df, ('additive', 'epistatic'),
            (count_text(T3_df, 'additive', 'additive: singles model summed'), count_text(T3_df, 'epistatic', 'epistatic: model scores the double')),
            "Spearman's ρ, double mutants", (0.0, 1.16), tick_fs=8.8,
        )
        if p_spearman_ser is not None:
            b_11l_c = B
            top_a = _draw_pair_brackets(ax_a, cols3, T3_df, p_spearman_ser, p_name_map=name_map, B_p=b_11l_c)
            if top_a > 1.16:
                ax_a.set_ylim(0.0, top_a)
    ax_a.text(-0.035, 1.04, 'a', transform=ax_a.transAxes, fontsize=15, fontweight='bold', va='top', ha='right')

    # Row b: 4-level domain-grouped epistasis hierarchy with dG_add > 0 overlay
    n_lv_b = len(LEVELS_MAIN)
    gs_b = gs[1].subgridspec(1, n_lv_b, wspace=0.14)
    axes_b = [fig.add_subplot(gs_b[0, k]) for k in range(n_lv_b)]
    for k in range(1, n_lv_b):
        axes_b[k].sharey(axes_b[0])
        plt.setp(axes_b[k].get_yticklabels(), visible=False)
    _draw_hierarchy_axes(axes_b, T_p0, p0_entries, LEVELS_MAIN, overlay_sub0=True, compact_fonts=True)
    axes_b[0].text(-0.22, 1.14, 'b', transform=axes_b[0].transAxes, fontsize=15, fontweight='bold', va='top', ha='right')

    # Row c: Beyond-global saturation-subtracted residual scatters (ESM-MSR vs 3 transfer baselines)
    gs_c = gs[3].subgridspec(1, 4, wspace=0.18)
    axes_c = [fig.add_subplot(gs_c[0, k]) for k in range(4)]
    spurs_key = 'spurs_unf' if have_unf else 'SPURS multi'
    scatter_specs = [
        ('p0', 'ESM-MSR Dual-view', P0_EPI_NAME),
        (spurs_key, 'SPURS-multi (trained adapter)', 'SPURS multi'),
        ('ME stage 2', 'MutateEverything Stage 2', 'ME stage 2'),
        ('ThermoMPNN-D', 'ThermoMPNN-D', 'ThermoMPNN-D'),
    ]
    rm_base = EPI_LIB.beyond_per_domain(tables_map[('p0', 1)], 'epi')[0]
    for idx_c, (ax_c, (t_key, title_c, csv_nm)) in enumerate(zip(axes_c, scatter_specs)):
        rp_seeds = [EPI_LIB.beyond_per_domain(tables_map[(t_key, s)], 'epi')[1] for s in (1, 2, 3) if (t_key, s) in tables_map]
        rp_mean = np.mean(rp_seeds, axis=0)
        ok = np.isfinite(rm_base) & np.isfinite(rp_mean)
        style.density_scatter(ax_c, rp_mean[ok], rm_base[ok], s=3, cmap='viridis', line=True, max_points=15000, label_stats=False)
        ax_c.axhline(0, color='#bbbbbb', lw=0.7)
        ax_c.axvline(0, color='#bbbbbb', lw=0.7)
        b_row = T_p0[(T_p0['model'] == csv_nm) & (T_p0['metric'] == 'beyond_rho')].iloc[0]
        n_row = T_p0[(T_p0['model'] == csv_nm) & (T_p0['metric'] == 'naive_rho')].iloc[0]
        ax_c.set_title(title_c, fontsize=9.8, fontweight='bold' if t_key == 'p0' else 'normal')
        ax_c.text(
            0.04, 0.96, f'beyond ρ = {b_row.value:.3f}\nnaive ρ = {n_row.value:.3f}',
            transform=ax_c.transAxes, va='top', fontsize=8.4,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#cccccc', alpha=0.9),
        )
        ax_c.set_xlabel("predicted residual r' (kcal/mol)", fontsize=9.0)
        if idx_c == 0:
            ax_c.set_ylabel('measured residual r (kcal/mol)', fontsize=9.2)
    axes_c[0].text(-0.18, 1.12, 'c', transform=axes_c[0].transAxes, fontsize=15, fontweight='bold', va='top', ha='right')

    foot_c = (
        f'Homology-Restricted MegaScale test set (12,455 measured doubles across 13 domains with pairs; 95% intervals from resampling domains & triplicate seeds, B = {B:,}). '
        "a, Per-domain Spearman's ρ on double mutants comparing additive single-mutant sums (hatched) against direct double-mutant models (solid; brackets: one-sided paired bootstrap p-values). "
        'b, Five-level epistasis hierarchy from raw δΔΔG to double-centered cell ranks; black dashes show performance on unsaturated doubles (ΔG_add > 0 kcal/mol); red dotted line in panel 1 shows the −ΔG_add floor-saturation ceiling. '
        'c, Saturation-subtracted epistasis residuals (measured r = δΔΔG − E[δΔΔG | ΔG_add], seed-mean predicted r\' = δΔΔG\' − E[δΔΔG\' | ΔΔG\'_A + ΔΔG\'_B] without dG_wt) for ESM-MSR vs retrained transfer baselines.'
    )
    kw_f = dict(fontsize=8.0, color='#444444')
    fig.text(0.012, 0.006, style.wrap_to_px(fig, foot_c, 0.975 * fig.bbox.width, **kw_f), va='bottom', ha='left', **kw_f)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.955, bottom=0.075)
    style.save(fig, out_main / 'epistasis_main_composite')


def build_supp_figure5(T_mk: pd.DataFrame | None = None) -> Path:
    """Build Supplementary Figure 5 (`00_supplementary_figs/supp_figure5.{png,pdf}`).

    ESM-MSR masking ablations across all five pooled epistasis levels (`LEVELS_CELL_MAG`,
    with `dG_add > 0` overlays and the `-dG_add` floor ceiling).
    """
    out_supp = out_dir('supplementary_figs')
    if T_mk is None:
        T_mk = pd.read_csv(out_supp / 'fig5_epistasis_levels_masking_bootstrap_test.csv')

    mk_entries = [
        _hier_entry(P0_EPI_NAME, 'ESM-MSR', 'ESM-MSR\n(unmasked)'),
        _hier_entry(P0_CTX_NAME, 'ESM-MSR', 'ESM-MSR\n(context control)', M.VARIANT_COLOR['ESM-MSR ctx ctrl']),
        _hier_entry(P1_EPI_NAME, 'ESM-MSR', 'ESM-MSR\n(one-at-a-time\nmasking)', M.VARIANT_COLOR['ESM-MSR independent masking']),
        _hier_entry(P1M_EPI_NAME, 'ESM-MSR', 'ESM-MSR\n(masked\nmarginal)', M.VARIANT_COLOR['ESM-MSR masked marginal']),
    ]

    nd = int(T_mk['n_domains'].iloc[0])
    nn = int(T_mk['n_doubles'].iloc[0])
    B_val = int(T_mk['B'].iloc[0])

    fig, axes = plt.subplots(1, len(LEVELS_CELL_MAG), figsize=(16.0, 5.4), sharey=True, facecolor='white')
    _draw_hierarchy_axes(axes, T_mk, mk_entries, LEVELS_CELL_MAG, overlay_sub0=True)
    fig.subplots_adjust(left=0.055, right=0.990, top=0.880, bottom=0.220, wspace=0.14)

    out_path = out_supp / 'supp_figure5'
    style.save(fig, out_path)
    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    note = (
        f'Supplementary Figure — ESM-MSR masking ablations across the four domain-grouped epistasis levels\n'
        f'================================================================================================\n\n'
        f'Homology-Restricted MegaScale test doubles with both singles measured (n = {nn:,} doubles across {nd} domains; '
        f'3 seeds averaged per model; whiskers: 95% joint domain x seed bootstrap, B = {B_val:,}; '
        'black horizontal dashes: unsaturated subset ΔG_add > 0 kcal/mol; red dotted line: −ΔG_add floor-saturation ceiling). '
        'All four levels are evaluated strictly per domain (mean Spearman\'s rho across the 13 domains): '
        '(1) raw non-additivity rho on raw δΔΔG; '
        '(2) floor-corrected epistasis rho subtracting per-domain quantile-bin smoothers (r = δΔΔG − E_d[δΔΔG | ΔG_add], r\' = δΔΔG\' − E_d[δΔΔG\' | L_A + L_B]; inside each domain ΔG_wt is constant so −ΔG_add collapses identically to 0.000); '
        '(3) partner rho across site-pair-centered partner-identity row/column offsets (>= 3 doubles) within each domain; '
        '(4) mutant interaction rho across NaN-aware double-centered mutant-pair cells within each domain (per-domain floor-corrected measured r vs. unsmoothed predicted δΔΔG\'). '
        'Masked marginal scoring collapses mutant-interaction-level epistasis to zero because its additive factorization cannot represent pairwise interactions.\n'
    )
    atomic_write_text(ann_dir / 'supp_figure5.txt', note)
    return out_path


def build_fig5a_epistasis_definitions_compare(B: int = 100, procs: int = 6, replot_only: bool = False) -> Path:
    """Build 2-row a/b supplementary Figure 5a (`00_supplementary_figs/fig5a_epistasis_levels_bars_test_p0.{png,pdf}`):
      - Panel a (top): Deployed double_AB − single_A − single_B everywhere:
        ProSST comb_AB − WT_A − WT_B, ProteinMPNN Two-shot − One-shot (N decoding orders for N mutations across 3 replicate seeds),
        ESM3-small-open Indep. masking − Masked singles;
        retrained models: ESM-MSR & ctx ctrl comb/ctx − WT_A − WT_B, Mutate Everything Stage 2 − Stage 1, ThermoMPNN-D − ThermoMPNN,
        SPURS-multi − SPURS-single; supervised: direct − sum of singles.
      - Panel b (bottom): Self-consistent within-model epistasis everywhere:
        comb_AB − (comb_A + comb_B) for ProSST, ESM-MSR, and ESM-MSR ctx ctrl;
        Indep._AB − Indep._add for ESM3-small-open; Two-shot_AB − One-shot_add for ProteinMPNN (single-mutant ProteinMPNN is One-shot);
        Stage 2_AB − (Stage 2_A + Stage 2_B) for Mutate Everything; SPURS_multi_epi (= SPURS_multi − SPURS_multi_additive)
        for SPURS-multi; native epistatic_pred for ThermoMPNN-D; direct − sum of singles for GeoDDG-3D and Rosetta.
    """
    out_supp = out_dir('supplementary_figs')
    csv_a = out_supp / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv'
    csv_b = out_supp / 'fig5_epistasis_levels_self_consistent_bootstrap_test.csv'
    if replot_only and csv_a.exists() and csv_b.exists():
        T_a = pd.read_csv(csv_a)
        T_b = pd.read_csv(csv_b)
        return _render_fig5a_from_tables(T_a, T_b, out_supp)
    fr = load_frame('tsuboyama_capped_test')
    sp, p = fr.spine, fr.preds
    ids = sp['id'].to_numpy(dtype=object)
    epi_sp = _prep_epi_spine(sp)
    dg_json = json.loads((REFERENCE / 'dG_wt.json').read_text())

    f_fin = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0'])
    revs = [_ctx_rev_for_seed(sp, 'test', s) for s in (1, 2, 3)]
    have_ctx = all(rv is not None for rv in revs)
    unf_dir = BASE / 'retrained' / 'spurs_unfrozen' / 'predictions'
    have_unf = all((unf_dir / f'seed{sd}' / 'tsuboyama_test.csv').exists() for sd in (1, 2, 3))
    c_exact = np.array([float(dg_json.get(k, np.nan)) for k in sp['code'].astype(str)])
    wt_true = np.where((sp['n_mut'] == 1).to_numpy(), sp['y'].to_numpy(float), sp['ddG_additive_ML'].to_numpy(float))

    # --- Panel a: strictly dual_AB - single_A - single_B (zero-shot strictly dual_AB - WT_A - WT_B) ---
    tables_a: dict[tuple[str, int], E.Table] = {}
    specs_a: list[tuple[str, str, str]] = []
    for s in (1, 2, 3):
        heads = ('epi', 'ctx', 'add') if have_ctx else ('epi', 'add')
        tables_a[('p0_a', s)] = _make_epi_table_fast(epi_sp, f_fin.preds['FINAL_p0:wt'][s - 1], f_fin.preds['FINAL_p0:comb'][s - 1], heads=heads, wt_rev=revs[s - 1] if have_ctx else None)
    specs_a.append((P0_EPI_NAME, 'p0_a', 'epi'))
    if have_ctx:
        specs_a.append((P0_CTX_NAME, 'p0_a', 'ctx'))
    for name, direct, add in [
        ('ProSST', 'prosst:comb', 'prosst'),
        ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
        ('ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:wt'),
        ('ME stage 2', 'me2', 'me1'),
        ('ThermoMPNN-D', 'tmpnnd', 'tmpnn'),
        ('GeoDDG-3D', 'geoddg', 'geoddg+'),
        ('Rosetta', 'rosetta', 'rosetta+'),
    ]:
        if direct not in p or add not in p:
            continue
        ns = p[direct].shape[0]
        for s in range(ns):
            tables_a[(name, s + 1)] = _make_epi_table_fast(epi_sp, p[add][min(s, p[add].shape[0] - 1)], p[direct][s], heads=('epi', 'add'))
        specs_a.append((name, name, 'epi'))
    if have_unf:
        for sd in (1, 2, 3):
            d_u = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_single_additive', 'SPURS_multi'], low_memory=False)
            s_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_single_additive'].to_numpy())
            m_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi'].to_numpy())
            tables_a[('spurs_a', sd)] = _make_epi_table_fast(epi_sp, s_u, m_u, heads=('epi', 'add'))
        specs_a.append(('SPURS multi', 'spurs_a', 'epi'))
    tables_a[('neg_dg_add', 1)] = _make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
    specs_a.append(('−dG_add', 'neg_dg_add', 'epi'))
    T_a, reps_a, metric_names = _fast_boot_epistasis_models(tables_a, specs_a, B=B, seed=11, jobs=procs)
    T_a = T_a.assign(split='test')
    atomic_to_csv(T_a, out_supp / 'fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv', index=False, float_format='%.5f')

    # --- Panel b: self-consistent dual_AB - dual_A - dual_B everywhere ---
    tables_b: dict[tuple[str, int], E.Table] = {}
    specs_b: list[tuple[str, str, str]] = []
    for s in (1, 2, 3):
        comb_s = f_fin.preds['FINAL_p0:comb'][s - 1]
        tables_b[('p0_sc', s)] = _make_epi_table_fast(epi_sp, comb_s, comb_s, heads=('epi', 'add'))
    specs_b.append((P0_EPI_NAME, 'p0_sc', 'epi'))
    if have_ctx:
        for s in (1, 2, 3):
            ctx_s = 0.5 * (f_fin.preds['FINAL_p0:wt'][s - 1] + revs[s - 1])
            tables_b[('ctx_sc', s)] = _make_epi_table_fast(epi_sp, ctx_s, ctx_s, heads=('epi', 'add'))
        specs_b.append((P0_CTX_NAME, 'ctx_sc', 'epi'))
    for name, direct, add in [
        ('ProSST', 'prosst:comb', 'prosst:comb'),
        ('ProteinMPNN', 'pmpnn', 'pmpnn+'),
        ('ESM3-small-open', 'msrrel@0:comb', 'msrrel@0:comb'),
        ('ME stage 2', 'me2', 'me2'),
        ('ThermoMPNN-D', 'tmpnnd', 'tmpnn'),
        ('GeoDDG-3D', 'geoddg', 'geoddg+'),
        ('Rosetta', 'rosetta', 'rosetta+'),
    ]:
        if direct not in p or add not in p:
            continue
        ns = p[direct].shape[0]
        for s in range(ns):
            tables_b[(name, s + 1)] = _make_epi_table_fast(epi_sp, p[add][min(s, p[add].shape[0] - 1)], p[direct][s], heads=('epi', 'add'))
        specs_b.append((name, name, 'epi'))
    if have_unf and all((unf_dir / f'seed{sd}' / 'tsuboyama_test_epi_head.csv.gz').exists() for sd in (1, 2, 3)):
        # Exact SPURSMulti internal delta-from-additive epistasis head:
        #   SPURS_multi = SPURS_multi_mlp_add + (-self.multi(h_A + h_B))
        # Passing wt=SPURS_multi_mlp_add and mt=SPURS_multi_chk yields dddG' = -self.multi(h_A + h_B) identically.
        for sd in (1, 2, 3):
            d_h = pd.read_csv(
                unf_dir / f'seed{sd}' / 'tsuboyama_test_epi_head.csv.gz',
                usecols=['uid', 'SPURS_multi_chk', 'SPURS_multi_mlp_add'],
                low_memory=False,
            )
            a_h = _align_id(ids, d_h['uid'].astype(str).to_numpy(), d_h['SPURS_multi_mlp_add'].to_numpy())
            m_h = _align_id(ids, d_h['uid'].astype(str).to_numpy(), d_h['SPURS_multi_chk'].to_numpy())
            tables_b[('spurs_sc', sd)] = _make_epi_table_fast(epi_sp, a_h, m_h, heads=('epi', 'add'))
        specs_b.append(('SPURS multi', 'spurs_sc', 'epi'))
    elif have_unf:
        for sd in (1, 2, 3):
            d_u = pd.read_csv(unf_dir / f'seed{sd}' / 'tsuboyama_test.csv', usecols=['uid', 'SPURS_multi_additive', 'SPURS_multi'], low_memory=False)
            a_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi_additive'].to_numpy())
            m_u = _align_id(ids, d_u['uid'].astype(str).to_numpy(), d_u['SPURS_multi'].to_numpy())
            tables_b[('spurs_sc', sd)] = _make_epi_table_fast(epi_sp, a_u, m_u, heads=('epi', 'add'))
        specs_b.append(('SPURS multi', 'spurs_sc', 'epi'))
    elif 'spursm' in p:
        for sd in range(p['spursm'].shape[0]):
            tables_b[('spurs_sc', sd + 1)] = _make_epi_table_fast(epi_sp, p['spursm'][sd], p['spursm'][sd], heads=('epi', 'add'))
        specs_b.append(('SPURS multi', 'spurs_sc', 'epi'))
    tables_b[('neg_dg_add', 1)] = _make_epi_table_fast(epi_sp, wt_true, -c_exact, heads=('epi', 'add'))
    specs_b.append(('−dG_add', 'neg_dg_add', 'epi'))

    T_b, reps_b, metric_names = _fast_boot_epistasis_models(tables_b, specs_b, B=B, seed=11, jobs=procs)
    T_b = T_b.assign(split='test')
    atomic_to_csv(T_b, out_supp / 'fig5_epistasis_levels_self_consistent_bootstrap_test.csv', index=False, float_format='%.5f')
    all_disp_b = [m[0] for m in specs_b]
    atomic_to_csv(_slice_paired_tests(T_b, reps_b, all_disp_b, metric_names, P0_EPI_NAME), out_supp / 'fig5_epistasis_levels_self_consistent_paired_test.csv', index=False, float_format='%.5f')
    return _render_fig5a_from_tables(T_a, T_b, out_supp)


def _render_fig5a_from_tables(T_a: pd.DataFrame, T_b: pd.DataFrame, out_supp: Path) -> Path:
    entries_a = hier_entries_deployed()
    entries_b = hier_entries_self_consistent()

    nd = int(T_a['n_domains'].iloc[0])
    nn = int(T_a['n_doubles'].iloc[0])
    B = int(T_a['B'].iloc[0])

    n_lv = len(LEVELS_CELL_MAG)
    fig = plt.figure(figsize=(16.0 if n_lv == 4 else 18.4, 12.2), facecolor='white')
    gs_a = fig.add_gridspec(1, n_lv, left=0.052, right=0.992, top=0.940, bottom=0.720, wspace=0.14)
    gs_b = fig.add_gridspec(1, n_lv, left=0.052, right=0.992, top=0.450, bottom=0.230, wspace=0.14)
    axes_a = [fig.add_subplot(gs_a[0, k]) for k in range(n_lv)]
    axes_b = [fig.add_subplot(gs_b[0, k]) for k in range(n_lv)]
    for k in range(1, n_lv):
        axes_a[k].sharey(axes_a[0])
        axes_a[k].tick_params(axis='y', labelleft=False)
        axes_b[k].sharey(axes_b[0])
        axes_b[k].tick_params(axis='y', labelleft=False)

    _draw_hierarchy_axes(axes_a, T_a, entries_a, LEVELS_CELL_MAG, overlay_sub0=True, compact_fonts=True, xt_fontsize=8.8)
    _draw_hierarchy_axes(axes_b, T_b, entries_b, LEVELS_CELL_MAG, overlay_sub0=True, compact_fonts=True, xt_fontsize=8.8)

    fig.canvas.draw()
    pa = axes_a[0].get_position()
    pb = axes_b[0].get_position()
    fig.text(0.008, pa.y1 + 0.052, 'a', ha='left', va='top', fontsize=15, fontweight='bold')
    fig.text(0.008, pb.y1 + 0.052, 'b', ha='left', va='top', fontsize=15, fontweight='bold')

    out_path = out_supp / 'fig5a_epistasis_levels_bars_test_p0'
    style.save(fig, out_path)

    ann_dir = out_supp / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_txt = (
        "Supplementary Figure — Epistasis hierarchy under deployed cross-model vs. within-model definitions\n"
        "==================================================================================================\n\n"
        f"Homology-Restricted MegaScale test doubles with both singles measured (n = {nn:,} doubles across {nd} domains; "
        f"3-seed means for retrained models; whiskers: 95% joint domain x seed bootstrap, B = {B:,}; "
        "black horizontal dashes: unsaturated subset ΔG_add > 0 kcal/mol; red dotted line: −ΔG_add floor ceiling).\n\n"
        "Panel a — Deployed two-model / cross-view epistasis: "
        "ProSST and ESM-MSR use Dual_AB − WT_add; "
        "ProteinMPNN uses Two-shot_AB − One-shot_add (N decoding orders averaged across 3 stochastic seeds); "
        "ESM3-small-open uses Indep._AB − Masked_add; "
        "ESM-MSR (Dual-WT adapters*, context control never trained on doubles) uses Dual_AB − WT_add; "
        "Mutate Everything uses Stage 2_AB − Stage 1_add; "
        "ThermoMPNN uses ThermoMPNN-D_AB − ThermoMPNN_add; "
        "SPURS uses SPURS-multi_AB − SPURS-single_add; "
        "GeoDDG-3D and Rosetta use direct double AB − additive singles.\n\n"
        "Panel b — Within-model epistasis: "
        "ProSST, ESM-MSR, and ESM-MSR (Dual-WT adapters*) use Dual_AB − Dual_add; "
        "ESM3-small-open uses Indep._AB − Indep._add; "
        "Mutate Everything uses Stage 2_AB − Stage 2_add; "
        "SPURS (-multi epistasis head) directly evaluates SPURSMulti's internal delta-from-additive head "
        "(SPURS_multi − mlp_add); "
        "ProteinMPNN, ThermoMPNN, GeoDDG-3D, and Rosetta match Panel a.\n"
    )
    atomic_write_text(ann_dir / 'fig5a_epistasis_levels_bars_test_p0.txt', ann_txt)
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(STAGE, DESCRIPTION, with_split=True)
    ap.add_argument('--jobs', '--procs', dest='procs', type=int, default=8, help='Worker processes for epistasis hierarchy bootstrap')
    ap.add_argument('--only', choices=('all', 'core', 'bars', 'hierarchy', 'supp_figure4', 'supp_figure5', 'fig5a_compare'), default='all', help='Optional substage selector')
    args = ap.parse_args(argv)
    B = resolve_b(args)

    if args.only == 'fig5a_compare':
        out = build_fig5a_epistasis_definitions_compare(B=B, procs=args.procs)
        print(f'[p06:epistasis_hierarchy] Saved {out}.{{png,pdf}}')
        return 0
    if args.only == 'supp_figure4':
        out = build_supp_figure4()
        print(f'[p06:epistasis_hierarchy] Saved {out}.{{png,pdf}}')
        return 0
    if args.only == 'supp_figure5':
        out = build_supp_figure5()
        print(f'[p06:epistasis_hierarchy] Saved {out}.{{png,pdf}}')
        return 0

    import time
    if args.only in ('all', 'core'):
        t0 = time.perf_counter()
        run_core_epistasis(B=B, split=args.split)
        print(f'  [p06:{args.split}] core_epistasis             B={B:4d}  {time.perf_counter() - t0:5.1f}s', flush=True)
    T3_df, p_ser = None, None
    if args.only in ('all', 'bars'):
        t1 = time.perf_counter()
        T3_df, p_ser = run_publication_epistasis_bars(B=B, split=args.split)
        print(f'  [p06:{args.split}] publication_epistasis_bars B={B:4d}  {time.perf_counter() - t1:5.1f}s', flush=True)
    if args.only in ('all', 'hierarchy'):
        t2 = time.perf_counter()
        run_hierarchy_and_composite(B=B, split=args.split, procs=args.procs, T3_df=T3_df, p_spearman_ser=p_ser)
        if args.split == 'capped':
            build_fig5a_epistasis_definitions_compare(B=B, procs=args.procs)
        print(f'  [p06:{args.split}] hierarchy_and_composite    B={B:4d}  {time.perf_counter() - t2:5.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
