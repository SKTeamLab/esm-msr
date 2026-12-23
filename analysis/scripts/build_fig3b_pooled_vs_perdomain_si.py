#!/usr/bin/env python3
"""Build Supplementary Figure `_fig3b_pooled_vs_per_domain.{png,pdf}` (stacked 3-row a/b/c comparison):
  a: All Pooled Spearman's rho WITHOUT Tobit link (raw / unlinked predictions for every model)
  b: All Pooled Spearman's rho WITH Tobit observation link on the three cDNA-display proteolysis
     benchmarks (MegaScale test, MGnify, Rocklin Designs) for calibrated kcal/mol predictors,
     with ΔG_WT-only floor baselines shown as dashed lines; uncalibrated zero-shot log-odds
     models and Domainome (cellular abundance, no proteolysis floor) remain unlinked.
  c: All Per-WT / Per-Domain mean Spearman's rho including sparse N < 10 scaffolds (all WTs /
     domains with N >= 3, where Spearman's rho is non-degenerate; invariant to monotonic links).

Clean SI figure policy: no embedded titles, panel banners, or caption footnotes inside the image;
all full descriptions are written to `annotations/_fig3b_pooled_vs_per_domain.txt`.

Usage:
    PYTHONPATH=src:analysis python analysis/scripts/build_fig3b_pooled_vs_perdomain_si.py --B 100
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import style
from msr_analysis.boot import PooledRanks, ci
from msr_analysis.data import Frame, load_frame
from msr_analysis.external import seed_frame
from msr_analysis.heldout import excluded as heldout_excluded
from msr_analysis.paths import CACHE, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.registry import MODELS
from msr_analysis.stats import boot_domain_seeds, make_domain_seed_draws
from msr_analysis.tobit import TOBIT, linked
from pipelines import p04_mgnify_rocklin as p04
from pipelines import p05_summary_main as p05
from pipelines._tsu_common import load_tsu_test_frame, per_library, rho_fn

MODEL_ORDER = list(p05.MODEL_ORDER)
KCAL_TOBIT = frozenset({
    'ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS',
    'GeoDDG-3D', 'Rosetta', 'ESM3ΔG',
})


def _batched_pooled_boot(
    preds_by_model: dict[str, list[np.ndarray]],
    y: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    *,
    B: int = 100,
    seed: int = 17,
    workers: int = 8,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """Batched O(n) pooled Spearman's rho + paired group x seed bootstrap across all models at once."""
    rng = np.random.default_rng(seed)
    scaf_counts = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=B).astype(np.int32)
    seed_draws = rng.integers(0, 3, size=(B, 3)).astype(np.int32)

    full_models: dict[str, list[PooledRanks]] = {}
    partial_models: dict[str, list[np.ndarray]] = {}
    y_fin = np.isfinite(y)
    for m, p_list in preds_by_model.items():
        ok = y_fin.copy()
        for p in p_list:
            ok &= np.isfinite(p)
        if ok.all():
            full_models[m] = [PooledRanks(p) for p in p_list]
        else:
            partial_models[m] = p_list

    pts: dict[str, float] = {}
    cis_out: dict[str, tuple[float, float]] = {}

    if full_models:
        ry_prep = PooledRanks(y, need_inv=True)
        pt_m, reps_m = p04._eval_pooled_fast(
            full_models, ry_prep, len(y), group_codes, scaf_counts, seed_draws, workers=workers, unit='scaffold',
        )
        for m in full_models:
            pts[m] = float(pt_m[m][0])
            lo_v, hi_v = np.nanpercentile(reps_m[m], [2.5, 97.5])
            cis_out[m] = (float(lo_v), float(hi_v))

    for m, p_list in partial_models.items():
        ok = y_fin.copy()
        for p in p_list:
            ok &= np.isfinite(p)
        idx = np.flatnonzero(ok)
        ry_p = PooledRanks(y[idx], need_inv=True)
        xrs_p = [PooledRanks(p[idx]) for p in p_list]
        pt_m, reps_m = p04._eval_pooled_fast(
            {m: xrs_p}, ry_p, len(idx), group_codes[idx], scaf_counts, seed_draws, workers=workers, unit='scaffold',
        )
        pts[m] = float(pt_m[m][0])
        lo_v, hi_v = np.nanpercentile(reps_m[m], [2.5, 97.5])
        cis_out[m] = (float(lo_v), float(hi_v))

    return pts, cis_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    B = int(args.B)
    workers = int(args.workers)

    raw_table: dict[tuple[str, str], float] = {}
    raw_cis: dict[tuple[str, str], tuple[float, float]] = {}
    tobit_table: dict[tuple[str, str], float] = {}
    tobit_cis: dict[tuple[str, str], tuple[float, float]] = {}
    perdom_table: dict[tuple[str, str], float] = {}
    perdom_cis: dict[tuple[str, str], tuple[float, float]] = {}
    hollow_pooled: set[tuple[str, str]] = set()
    hollow_perdom: set[tuple[str, str]] = set()
    rings_set: set[tuple[str, str]] = set()
    floor_ref: dict[str, float] = {}

    # 1. MegaScale test (33 domains, 48,740 variants; min N = 635)
    print(f'[1/4] MegaScale test (B={B})...', flush=True)
    fr_ms, _ = load_tsu_test_frame(split='capped')
    with open(CACHE / 'frame_tsuboyama_capped_test.pkl', 'rb') as f:
        fr_raw = pickle.load(f)
    use_ms = fr_ms.spine['use'].to_numpy()
    is_dbl_ms = fr_ms.spine['n_mut'].to_numpy() >= 2
    y_ms = fr_ms.spine['y'].to_numpy(float)[use_ms]
    dg_wt_ms = fr_ms.spine['dG_wt'].to_numpy(float)[use_ms]
    code_ms, uniq_ms = pd.factorize(fr_ms.spine['group'].astype(str).to_numpy()[use_ms])
    floor_ref['MegaScale'] = float(
        spearmanr(linked(np.full_like(dg_wt_ms, np.nanmean(y_ms)), dg_wt_ms, **TOBIT), y_ms).statistic
    )

    def _comp(fr_src, ks, kd):
        a = fr_src.preds[ks].copy()
        a[:, is_dbl_ms] = fr_src.preds[kd][:, is_dbl_ms]
        return a

    ms_raw = {
        'ProSST': fr_ms.preds['prosst'],
        'ProteinMPNN': fr_ms.preds['pmpnn'],
        'ESM3-small-open': _comp(fr_ms, 'msrrel@0:wt', 'msrrel@0:comb'),
        'ESM-MSR σ=0.5': _comp(fr_raw, 'msrp0@0.5:wt', 'msrp0@0.5:comb'),
        'ESM-MSR': _comp(fr_ms, 'msrp0:wt', 'msrp0:comb'),
        'MutateEverything': _comp(fr_ms, 'me1', 'me2'),
        'ThermoMPNN': _comp(fr_ms, 'tmpnn', 'tmpnnd'),
        'SPURS': _comp(fr_ms, 'spurs', 'spursm'),
        'GeoDDG-3D': fr_ms.preds['geoddg'],
        'Rosetta': fr_ms.preds['rosetta'],
        'ESM3ΔG': fr_raw.preds['esm3dg'],
    }
    ms_raw_preds = {m: [arr[i, use_ms] for i in range(arr.shape[0])] for m, arr in ms_raw.items()}
    ms_tob_preds = {
        m: ([linked(arr[i, use_ms], dg_wt_ms, **TOBIT) for i in range(arr.shape[0])]
            if m in KCAL_TOBIT else [arr[i, use_ms] for i in range(arr.shape[0])])
        for m, arr in ms_raw.items()
    }
    pt_r, ci_r = _batched_pooled_boot(ms_raw_preds, y_ms, code_ms, len(uniq_ms), B=B, seed=101, workers=workers)
    pt_t, ci_t = _batched_pooled_boot(ms_tob_preds, y_ms, code_ms, len(uniq_ms), B=B, seed=101, workers=workers)
    for m in pt_r:
        raw_table[('MegaScale', m)] = pt_r[m]
        raw_cis[('MegaScale', m)] = ci_r[m]
        tobit_table[('MegaScale', m)] = pt_t[m]
        tobit_cis[('MegaScale', m)] = ci_t[m]

    fr_all_ms = Frame('tsu_capped_test', fr_ms.spine, ms_raw)
    vmap_ms = {m: per_library(fr_all_ms, m, use_ms, rho_fn, 3) for m in ms_raw}
    common_d = sorted(set.intersection(*(set(v.index) for v in vmap_ms.values())))
    d_cnt, _ = make_domain_seed_draws(len(common_d), B=B, seed=101, seed_counts=(3,))
    for m, df_v in vmap_ms.items():
        arr = df_v.reindex(common_d).to_numpy(float)
        pt_v, reps_v = boot_domain_seeds(arr, B=B, seed=101, counts=d_cnt, family=m)
        perdom_table[('MegaScale', m)] = float(pt_v)
        perdom_cis[('MegaScale', m)] = tuple(float(x) for x in ci(reps_v))
    hollow_pooled.add(('MegaScale', 'ProSST'))
    hollow_perdom.add(('MegaScale', 'ProSST'))
    rings_set.add(('MegaScale', 'ESM3ΔG'))

    # 2 & 3. MGnify (all 612,406 vars / 81,949 WTs N>=3) & Rocklin (109,581 vars / 622 WTs N>=3)
    for step_idx, (ds_key, ds_name, cfg) in enumerate(
        (
            ('MGnify', 'MGnify', dict(run='all', src='mgnify')),
            ('Rocklin', 'Rocklin designs', dict(run='rdenovo', src='rocklin_denovo')),
        ),
        start=2,
    ):
        print(f'[{step_idx}/4] {ds_name} (B={B})...', flush=True)
        d_df, preds_mg = p04._prepare_heldout_models(cfg)
        if 'ProSST' in preds_mg:
            hollow_pooled.add((ds_key, 'ProSST'))
            hollow_perdom.add((ds_key, 'ProSST'))

        code, uniq = pd.factorize(d_df['code_wt'])
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        y_mg = d_df['y'].to_numpy(float)
        dg_wt = d_df['dG_wt'].to_numpy(float)
        cnt = np.bincount(code, minlength=n_uniq)
        floor_ref[ds_key] = float(
            spearmanr(linked(np.full_like(dg_wt, np.nanmean(y_mg)), dg_wt, **TOBIT), y_mg).statistic
        )

        raw_map: dict[str, list[np.ndarray]] = {}
        tob_map: dict[str, list[np.ndarray]] = {}
        for mn, (_ro, P_raw, P_pool) in preds_mg.items():
            if mn not in p05.INFERRED_MODEL:
                continue
            m_key = p05.INFERRED_MODEL[mn]
            raw_map[m_key] = P_raw
            tob_map[m_key] = P_pool

        pt_r, ci_r = _batched_pooled_boot(raw_map, y_mg, code, n_uniq, B=B, seed=201, workers=workers)
        pt_t, ci_t = _batched_pooled_boot(tob_map, y_mg, code, n_uniq, B=B, seed=201, workers=workers)
        for m in pt_r:
            raw_table[(ds_key, m)] = pt_r[m]
            raw_cis[(ds_key, m)] = ci_r[m]
            tobit_table[(ds_key, m)] = pt_t[m]
            tobit_cis[(ds_key, m)] = ci_t[m]

        m_n3 = cnt >= 3
        n_wt_n3 = int(m_n3.sum())
        scaf_cnt_n3 = np.random.default_rng(3).multinomial(n_wt_n3, np.full(n_wt_n3, 1.0 / n_wt_n3), size=B).astype(float)
        for mn, (_ro, P_raw, _P_pool) in preds_mg.items():
            if mn not in p05.INFERRED_MODEL:
                continue
            m_key = p05.INFERRED_MODEL[mn]
            V_all = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, p, y_mg) for p in P_raw])
            V_n3 = V_all[m_n3]
            pt_v, reps_v = boot_domain_seeds(V_n3, B=B, seed=17, counts=scaf_cnt_n3, family=m_key)
            perdom_table[(ds_key, m_key)] = float(pt_v)
            perdom_cis[(ds_key, m_key)] = tuple(float(x) for x in ci(reps_v))
        rings_set.add((ds_key, 'ESM3ΔG'))
        rings_set.add((ds_key, 'GeoDDG-3D'))

    # 4. Domainome (436 held-out domains, 451,569 variants; min N = 306)
    print(f'[4/4] Domainome (B={B})...', flush=True)
    dom_fr = load_frame('domainome')
    dom_s, _ = seed_frame('domainome', dom_fr, models=MODEL_ORDER)
    hom_dom = heldout_excluded('domainome')
    use_d = dom_s.spine['use'].to_numpy() & ~dom_s.spine['group'].astype(str).isin(hom_dom).to_numpy()
    y_d = dom_s.spine['y'].to_numpy(float)[use_d]
    code_d, uniq_d = pd.factorize(dom_s.spine['group'].astype(str).to_numpy()[use_d])
    dom_pool_preds = {m: [arr[i, use_d] for i in range(arr.shape[0])] for m, arr in dom_s.preds.items() if m in MODEL_ORDER}
    pt_dp, ci_dp = _batched_pooled_boot(dom_pool_preds, y_d, code_d, len(uniq_d), B=B, seed=301, workers=workers)
    for m in pt_dp:
        raw_table[('Domainome', m)] = pt_dp[m]
        raw_cis[('Domainome', m)] = ci_dp[m]
        tobit_table[('Domainome', m)] = pt_dp[m]
        tobit_cis[('Domainome', m)] = ci_dp[m]

    d_cnt_dom = np.random.default_rng(30).multinomial(len(uniq_d), np.full(len(uniq_d), 1.0 / len(uniq_d)), size=B).astype(float)
    for m, arr in dom_s.preds.items():
        if m not in MODEL_ORDER:
            continue
        V_d = np.column_stack([p04._scaffold_rho_per_seed(code_d, len(uniq_d), arr[i, use_d], y_d) for i in range(arr.shape[0])])
        pt_v, reps_v = boot_domain_seeds(V_d, B=B, seed=30, counts=d_cnt_dom, family=m)
        perdom_table[('Domainome', m)] = float(pt_v)
        perdom_cis[('Domainome', m)] = tuple(float(x) for x in ci(reps_v))
    for m in p05.HOLLOW_DOMAINOME:
        hollow_pooled.add(('Domainome', m))
        hollow_perdom.add(('Domainome', m))
    rings_set.add(('Domainome', 'GeoDDG-3D'))
    rings_set.add(('Domainome', 'ESM3ΔG'))

    # Render clean 3-row stacked a/b/c SI figure (no embedded title, subtitles, or footnotes)
    groups = ['MegaScale', 'MGnify', 'Rocklin', 'Domainome']
    lbl_raw = [
        'MegaScale test\n(33 domains, 48.7k vars;\nwithout Tobit)',
        'MGnify pooled\n(140,694 WTs, 612k vars;\nwithout Tobit)',
        'Rocklin pooled\n(623 WTs, 110k vars;\nwithout Tobit)',
        'Domainome pooled\n(436 domains, 452k vars;\nraw)',
    ]
    lbl_tob = [
        'MegaScale test\n(33 domains, 48.7k vars;\nTobit-linked)',
        'MGnify pooled\n(140,694 WTs, 612k vars;\nTobit-linked)',
        'Rocklin pooled\n(623 WTs, 110k vars;\nTobit-linked)',
        'Domainome pooled\n(436 domains, 452k vars;\nno floor, raw)',
    ]
    lbl_dom = [
        'MegaScale test\n(33 held-out domains;\n48.7k vars)',
        'MGnify avg.\n(81,949 WTs N ≥ 3;\n500k vars)',
        'Rocklin avg.\n(622 WTs N ≥ 3;\n110k vars)',
        'Domainome avg.\n(436 held-out domains;\n452k vars)',
    ]
    label_ov = {
        'Rosetta': 'Rosetta',
        'ESM-MSR': 'ESM-MSR σ = 1.0',
        'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5',
        'ESM3-small-open': 'ESM3-small-open',
    }
    style_ov = {k: {'label': v} for k, v in label_ov.items()}
    ov_pool = {
        ('MegaScale', 'ESM3ΔG'): 'H 41%',
        ('MGnify', 'GeoDDG-3D'): 'H 14%',
        ('MGnify', 'ESM3ΔG'): 'M 54%,\nP 98%',
        ('Rocklin', 'GeoDDG-3D'): 'H 6%',
        ('Rocklin', 'ESM3ΔG'): 'H 1%',
        ('Domainome', 'GeoDDG-3D'): 'P 6%,\nH 31%',
        ('Domainome', 'ESM3ΔG'): 'P 0.6%,\nH 14%',
    }
    ov_dom = {
        ('MegaScale', 'ESM3ΔG'): 'H 41%',
        ('MGnify', 'GeoDDG-3D'): 'H 14%',
        ('MGnify', 'ESM3ΔG'): 'M 45%,\nP 98%',
        ('Rocklin', 'GeoDDG-3D'): 'H 6%',
        ('Rocklin', 'ESM3ΔG'): 'H 1%',
        ('Domainome', 'GeoDDG-3D'): 'P 6%,\nH 31%',
        ('Domainome', 'ESM3ΔG'): 'P 0.6%,\nH 14%',
    }

    fig = plt.figure(figsize=(11.6, 13.6), facecolor='white')
    axa = fig.add_axes([0.090, 0.675, 0.890, 0.232])
    axb = fig.add_axes([0.090, 0.370, 0.890, 0.232])
    axc = fig.add_axes([0.090, 0.065, 0.890, 0.232])

    panels = (
        (axa, raw_table, raw_cis, hollow_pooled, lbl_raw, ov_pool,
         "Spearman's ρ\n(pooled, without Tobit)", False, {'MGnify', 'Rocklin'}),
        (axb, tobit_table, tobit_cis, hollow_pooled, lbl_tob, ov_pool,
         "Spearman's ρ\n(pooled, with Tobit link)", True, {'MGnify', 'Rocklin'}),
        (axc, perdom_table, perdom_cis, hollow_perdom, lbl_dom, ov_dom,
         "Spearman's ρ\n(mean over WTs / domains)", False, {'MegaScale', 'MGnify', 'Rocklin'}),
    )

    for ax, tbl, cis_d, hol, xlabs, ov_map, ylab, show_floor, above_set in panels:
        style.dot_panel(
            ax, groups, MODEL_ORDER, tbl, cis_d,
            highlight=['ESM-MSR', 'ESM-MSR σ=0.5'], highlight_scale=1.08, hollow=hol,
            ylabel=ylab, xlabels=xlabs, rot=0, size=6.2, spread=0.82, ylim=(0.04, 0.96), style_overrides=style_ov,
        )
        if show_floor:
            for g_i, g in enumerate(groups):
                if g in floor_ref:
                    fv = floor_ref[g]
                    ax.hlines(fv, g_i - 0.45, g_i + 0.45, colors='#555555', linestyles='--', lw=1.25, zorder=2)
                    below = (g == 'Rocklin')
                    ax.text(
                        g_i - 0.44, fv - 0.018 if below else fv + 0.016,
                        rf'$\Delta G_{{\mathrm{{WT}}}}$ floor ({fv:.2f})',
                        ha='left', va='top' if below else 'bottom',
                        fontsize=8.6, color='#444444', fontweight='medium',
                        bbox=dict(fc='white', ec='none', alpha=0.82, pad=0.25), zorder=7,
                    )
        offs = np.linspace(-0.41, 0.41, len(MODEL_ORDER))
        for (g, m) in sorted(rings_set, key=lambda k: MODEL_ORDER.index(k[1])):
            x_pt = groups.index(g) + offs[MODEL_ORDER.index(m)]
            y_pt = tbl[(g, m)]
            ax.plot(x_pt, y_pt, marker='o', ms=12.0, mfc='none', mec=style.RING, mew=1.2, ls='none', zorder=6)
            lbl = ov_map.get((g, m))
            if lbl:
                lo_c, hi_c = cis_d.get((g, m), (y_pt, y_pt))
                above = (m == 'ESM3ΔG') and (g in above_set or g == 'Domainome')
                y_txt = (hi_c if np.isfinite(hi_c) else y_pt) + 0.032 if above else (lo_c if np.isfinite(lo_c) else y_pt) - 0.036
                x_txt = x_pt - (0.08 if (g == 'Domainome' and m == 'ESM3ΔG') else 0.0)
                ax.text(
                    x_txt, y_txt, lbl, ha='center', va='bottom' if above else 'top',
                    fontsize=9.1, fontweight='semibold', color=style.RING, zorder=8, linespacing=0.95,
                    bbox=dict(fc='white', ec='none', alpha=0.80, pad=0.3),
                )
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.tick_params(axis='both', labelsize=10.6)
        ax.yaxis.label.set_fontsize(11.4)

    hs = [Line2D([0], [0], label=label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=7.0)) for m in MODEL_ORDER]
    hs.append(Line2D([0], [0], marker='o', ms=8.8, mfc='none', mec=style.RING, mew=1.2, ls='none', label='training overlap (GeoDDG-3D, ESM3ΔG)'))
    grey_v = '#555555'
    hs += [
        Line2D([0], [0], marker='s', ms=7.0, mfc=grey_v, mec=grey_v, ls='none', label='filled: singles + multi models'),
        Line2D([0], [0], marker='s', ms=7.0 * style.HOLLOW_SIZE, mfc='white', mec=grey_v, mew=style.HOLLOW_MEW, ls='none', label='hollow: singles / additive only'),
        Line2D([0], [0], color='#555555', ls='--', lw=1.25, label=r'$\Delta G_{\mathrm{WT}}$-only floor (panel b)'),
    ]
    fig.legend(
        handles=hs, loc='upper center', bbox_to_anchor=(0.525, 0.993), ncol=5, fontsize=9.2,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.82, handletextpad=0.30, borderpad=0.34, labelspacing=0.28,
    )

    for ax_x, lt in ((axa, 'a'), (axb, 'b'), (axc, 'c')):
        pos = ax_x.get_position()
        fig.text(pos.x0 - 0.076, pos.y1 + 0.008, lt, ha='left', va='top', fontsize=15.5, fontweight='bold')

    out_si = results_dir('supplementary_figs', create=True)
    style.save(fig, out_si / '_fig3b_pooled_vs_per_domain')

    # Save Source Data CSV
    src_dir = out_si / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    sd_rows = []
    for g in groups:
        for m in MODEL_ORDER:
            if (g, m) not in raw_table:
                continue
            lo_r, hi_r = raw_cis[(g, m)]
            lo_t, hi_t = tobit_cis[(g, m)]
            lo_d, hi_d = perdom_cis[(g, m)]
            sd_rows.append(dict(
                benchmark=g, model=m,
                rho_pooled_raw=raw_table[(g, m)], ci_pooled_raw_lo=lo_r, ci_pooled_raw_hi=hi_r,
                rho_pooled_tobit=tobit_table[(g, m)], ci_pooled_tobit_lo=lo_t, ci_pooled_tobit_hi=hi_t,
                tobit_applied=(g != 'Domainome' and m in KCAL_TOBIT),
                dg_wt_floor_rho=floor_ref.get(g, np.nan),
                rho_per_wt_n3=perdom_table[(g, m)], ci_per_wt_n3_lo=lo_d, ci_per_wt_n3_hi=hi_d,
                B=B,
            ))
    atomic_to_csv(pd.DataFrame(sd_rows), src_dir / '_fig3b_pooled_vs_per_domain_sourcedata.csv', index=False, float_format='%.5f')

    ann_dir = out_si / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_text = (
        "Supplementary Figure — Cross-model generalization on all held-out variants: Pooled (without and with Tobit) vs. Per-WT/Domain Mean (N >= 3)\n"
        "===========================================================================================================================================\n\n"
        "Companion sensitivity analysis to Main-Text Figure 3b evaluating 100% of held-out variants (including the 96.1% of held-out MGnify scaffolds "
        "with N < 10 measured variants omitted from the Main Figure 3b per-WT average) across the four stability benchmarks where cross-protein "
        "pooling is physically meaningful (ProteinGym is excluded because assays span incomparable experimental fitness scales).\n\n"
        "a. Pooled Spearman's rho WITHOUT Tobit observation link (raw / unlinked predictions for every model): Homology-Restricted MegaScale test "
        "(48,740 variants across 33 domains), all held-out MGnify Stability variants (612,406 variants across 140,694 WTs), all held-out Rocklin "
        "de novo designs (109,581 variants across 623 WTs), and all held-out Domainome variants (451,569 variants across 436 domains). Whiskers show "
        "95% paired [domain/WT x seed] bootstrap intervals (B = " + f"{B:,}" + ").\n\n"
        "b. Pooled Spearman's rho WITH the fixed cDNA-display proteolysis Tobit observation link h(ΔG_WT + ΔΔG_hat) - ΔG_WT "
        "(mu_f = -0.14, sigma_f = 0.50, sigma_y = 0.28 kcal/mol) applied to all calibrated kcal/mol ΔΔG predictors (deployed ESM-MSR [WT-view on singles + Dual-view on multi] at σ = 0.5 and σ = 1.0, "
        "Mutate Everything [Stage 1 singles + Stage 2 multi], ThermoMPNN / ThermoMPNN-D, SPURS / SPURS-multi, GeoDDG-3D, Rosetta Cartesian ΔΔG "
        "scaled by 1/2.94, and ESM3ΔG) across the three proteolysis benchmarks (MegaScale test, MGnify, Rocklin Designs). Uncalibrated zero-shot "
        "log-odds models (ProSST WT-view across all suites, ProteinMPNN, ESM3-small-open) remain unlinked "
        "because adding kcal/mol ΔG_WT to raw log-odds is unit-inconsistent; Domainome (cellular abundance, no proteolysis floor) is unchanged. "
        "Dashed horizontal lines mark the ΔG_WT-only floor baseline (constant ΔΔG_hat = mean measured ΔΔG passed through the Tobit link; zero "
        f"mutation information): MegaScale test = {floor_ref['MegaScale']:.3f}, MGnify = {floor_ref['MGnify']:.3f}, Rocklin = {floor_ref['Rocklin']:.3f}.\n\n"
        "c. Per-WT / per-domain mean Spearman's rho retaining all WTs/domains with N >= 3 measured variants (the minimum for non-degenerate "
        "Spearman rank correlation; N = 1 is undefined and N = 2 is binary +/-1): MegaScale test (33 domains, min N = 635), MGnify "
        "(81,949 held-out WTs, 500,375 variants [81.7% of all held-out MGnify variants], vs. 5,505 WTs with N >= 10 in Main Figure 3b), "
        "Rocklin Designs (622 WTs, 109,579 variants [99.998%]), and Domainome (436 domains, min N = 306). Because per-WT Spearman's rho is "
        "invariant to monotonic observation links, no Tobit link is required. ProSST uses its canonical WT-view additive readout across all four suites (100% coverage).\n\n"
        "Red open rings mark documented training overlap matching SI Table S5 (>= 0.5% M/m/P/H rule) for ESM3ΔG "
        "(MegaScale test 'H 41%'; MGnify pooled 'M 54%, P 98%'; MGnify N >= 3 'M 45%, P 98%'; Rocklin Designs 'H 1%'; Domainome 'P 0.6%, H 14%') "
        "and GeoDDG-3D (clean 'h 7%' on MegaScale test; MGnify 'H 14%' across all 140,694 held-out WTs; Rocklin Designs 'H 6%'; Domainome 'P 6%, H 31%'). "
        "Across all three views on MGnify and Rocklin, deployed ESM-MSR remains the top-performing "
        f"clean model (MGnify raw {raw_table[('MGnify', 'ESM-MSR')]:.3f} vs. SPURS {raw_table[('MGnify', 'SPURS')]:.3f}; "
        f"MGnify Tobit {tobit_table[('MGnify', 'ESM-MSR')]:.3f} vs. SPURS {tobit_table[('MGnify', 'SPURS')]:.3f}; "
        f"MGnify N >= 3 {perdom_table[('MGnify', 'ESM-MSR')]:.3f} vs. SPURS {perdom_table[('MGnify', 'SPURS')]:.3f}; "
        f"Rocklin raw {raw_table[('Rocklin', 'ESM-MSR')]:.3f} vs. SPURS {raw_table[('Rocklin', 'SPURS')]:.3f}; "
        f"Rocklin Tobit {tobit_table[('Rocklin', 'ESM-MSR')]:.3f} vs. SPURS {tobit_table[('Rocklin', 'SPURS')]:.3f}; "
        f"Rocklin N >= 3 {perdom_table[('Rocklin', 'ESM-MSR')]:.3f} vs. SPURS {perdom_table[('Rocklin', 'SPURS')]:.3f}).\n"
    )
    atomic_write_text(ann_dir / '_fig3b_pooled_vs_per_domain.txt', ann_text)
    print(f'Saved unified 3-row SI figure -> {out_si / "_fig3b_pooled_vs_per_domain.png"}')


if __name__ == '__main__':
    main()
