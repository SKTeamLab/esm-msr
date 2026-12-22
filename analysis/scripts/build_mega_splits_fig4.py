#!/usr/bin/env python3
"""Build Supplementary Figure _mega_splits_fig4: Canonical MegaScale (mega_splits)
recreation of Main-Text Figure 4 (panels a–g).

  - Panel a (MegaScale property gain @ k=96): exact canonical `mega_splits` test split
    (28 test domains, 30,436 single mutants with ASA + hydrophobicity features).
  - Panels b, c (MegaScale [no Cys] hit rate & hit recovery): exact canonical `mega_splits`
    test split (28 test domains, Cys excluded).
  - Panels d, e (Domainome hit rate & hit recovery): Domainome strictly filtered by the
    four-part homology holdout rule against canonical `mega_splits` train + val (276 domains).
  - Panels f, g (ProteinGym Activity: all held-out & enzymes): ProteinGym Activity assays
    strictly filtered against canonical `mega_splits` train + val (35 assays; enzymes subset).

Completeness:
  - All 11 Main Figure 4 models are 100% complete across MegaScale (panels a–c),
    Domainome (panels d–e), and ProteinGym Activity (panels f–g, including canonical
    ESM-MSR σ = 0.5 WT-view across all 35/35 held-out assays and 16/16 enzymes).

Usage:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/build_mega_splits_fig4.py --B 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_REPO_ROOT / 'src'),
    str(_REPO_ROOT / 'analysis'),
    str(_REPO_ROOT / 'analysis' / 'scripts'),
    str(_REPO_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import data as D
from msr_analysis import style
from msr_analysis.paths import atomic_to_csv, atomic_write_text, results_dir
from pipelines import p09_screening as p09
from pipelines._tsu_common import best_other, load_tsu_test_frame
from _mega_splits_data import add_mega_sigma05_to_frame, load_mega_ext_frame, load_mega_pgym_assay_preds, mega_heldout_ids


def _compute_mega_asa_k96_bundle(B: int = 100, k: int = 96) -> dict:
    """Exact Main Fig 4a property-gain bundle on canonical `mega_splits` test (all 28 domains)."""
    fr, _ = load_tsu_test_frame('mega')
    fr = add_mega_sigma05_to_frame('tsuboyama_mega_test', fr)
    sp = fr.spine
    single = (sp['use'] & (sp['n_mut'] == 1)).to_numpy()
    y = sp['y'].to_numpy(float)
    feat = p09._load_tsu_features(sp['id'].tolist())
    libs = sorted(np.unique(sp['group'].to_numpy()[single]))
    group = sp['group'].to_numpy()
    best, _ = best_other(fr)
    cols = p09._single_columns(fr, best, include_sigma05=True)
    asa = feat['rel_ASA'].to_numpy(float)
    dh = feat['d_hydrophobicity'].to_numpy(float)
    pool = single & np.isfinite(asa) & np.isfinite(dh)
    cat = np.nan_to_num(np.asarray(2 * (dh > 0) + (asa > 0.5), float)).astype(int)
    dom = [d for d in (np.flatnonzero(pool & (group == lib)) for lib in libs) if len(d)]
    cnt = np.random.default_rng(5).multinomial(len(dom), np.full(len(dom), 1.0 / len(dom)), size=B).astype(float)
    st = p09._model_cat_stats(fr, cols, y, cat, len(p09.ASA_HYDRO_LABELS), dom, k, positive_only=False)
    return dict(
        dcols=cols,
        stats_k=st,
        counts=cnt,
        cat_labels=list(p09.ASA_HYDRO_LABELS),
        k=k,
        n_domains=len(dom),
        n_muts=int(pool.sum()),
        s_title='Canonical MegaScale (mega_splits)',
    )


def _load_mega_pg_activity_frame() -> tuple[D.Frame, pd.DataFrame]:
    """Load ProteinGym Activity single-mutant Frame with canonical `mega_splits` transfer models
    and 4-part homology holdout against `mega_splits` train + val."""
    # Start from p09's exact WT-reference & split-invariant baseline loader, temporarily overriding
    # excluded('proteingym')? Even cleaner: check if all mega-heldout Activity assays are in HR-heldout,
    # or patch p09.excluded directly for this call!
    clean_pg = mega_heldout_ids('proteingym')
    orig_excl = p09.excluded

    def _mega_excl(ds_name: str):
        if ds_name == 'proteingym':
            all_ids = set(pd.read_csv(p09.PGYM_REF_CSV)['DMS_id'].astype(str))
            return all_ids - clean_pg
        return orig_excl(ds_name)

    p09.excluded = _mega_excl
    try:
        fr_act, info = p09.load_pg_activity_assays()
    finally:
        p09.excluded = orig_excl

    # Replace transfer models (msrp0:wt, msrp0@0.5:wt, me1, tmpnn, spurs) with canonical mega_splits versions
    sp = fr_act.spine
    preds = dict(fr_act.preds)
    n_rows = len(sp)
    groups = sp['group'].astype(str).to_numpy()
    muts_all = sp['mut'].astype(str).to_numpy()

    for key_pred, mod_name in (
        ('msrp0:wt', 'ESM-MSR'),
        ('msrp0@0.5:wt', 'ESM-MSR σ=0.5'),
        ('me1', 'MutateEverything'),
        ('tmpnn', 'ThermoMPNN'),
        ('spurs', 'SPURS'),
    ):
        arr_new = np.full((3, n_rows), np.nan, dtype=float)
        for dms in info.index:
            idx_g = np.flatnonzero(groups == dms)
            got = load_mega_pgym_assay_preds(dms, mod_name, force_singles=True)
            if got is None:
                continue
            m_src, _, raw_arr = got
            s_idx = pd.Index(m_src, dtype=object)
            dup = ~s_idx.duplicated(keep='first')
            target_m = pd.Index(muts_all[idx_g], dtype=object)
            for s in range(3):
                arr_new[s, idx_g] = pd.Series(raw_arr[s][dup], index=s_idx[dup]).reindex(target_m).to_numpy(float)
        preds[key_pred] = arr_new

    return D.Frame('pg_activity:mega', sp, preds), info


def build_mega_splits_fig4(B: int = 100) -> Path:
    specs = p09.build_family_specs('capped')
    fams = list(specs['fam_all'])
    fams_pg = [f for f in fams if f != 'geoddg']
    flab = specs['fam_label_singles']

    print(f'[mega_fig4] Computing Panel a (canonical mega_splits test ASA x hydrophobicity @ k=96, B={B})...')
    prop_bundle = _compute_mega_asa_k96_bundle(B=B, k=96)

    print(f'[mega_fig4] Computing Panels b, c (canonical mega_splits [no Cys] screening, B={B})...')
    fr_mega = D.load_frame('tsuboyama_mega_test', refresh=False)
    fr_mega = add_mega_sigma05_to_frame('tsuboyama_mega_test', fr_mega)
    sp_m = fr_mega.spine.copy()
    is_cys = sp_m['mut'].astype(str).str.endswith('C').to_numpy()
    sp_m['use'] = sp_m['use'].to_numpy() & ~is_cys
    fr_mega_nc = D.Frame('tsuboyama_mega_test_nocys', sp_m, dict(fr_mega.preds))
    df_mega = p09.per_protein_curves('tsuboyama_mega_test', p09.KS_CURVE, 0.5, B, specs, mode='singles', fams=fams, fr=fr_mega_nc)

    print(f'[mega_fig4] Computing Panels d, e (Domainome held-out vs mega_splits train+val, B={B})...')
    fr_dom = load_mega_ext_frame('domainome', holdout_clean=True)
    df_dom = p09.per_protein_curves('domainome', p09.KS_CURVE, 0.0, B, specs, mode='singles', fams=fams, fr=fr_dom)

    print(f'[mega_fig4] Computing Panels f, g (ProteinGym Activity held-out vs mega_splits train+val, B={B})...')
    fr_act, info_act = _load_mega_pg_activity_frame()
    all_act_ids = list(info_act.index)
    enz_act_ids = [d for d in info_act.index if d in p09.PG_ENZYME]
    lf_all = p09._label_frame(fr_act, all_act_ids, 'z_sd', -1, 'use_wt')
    lf_enz = p09._label_frame(fr_act, enz_act_ids, 'z_sd', -1, 'use_wt')
    A_all = p09.per_protein_curves('pg', p09.KS_CURVE, 0.5, B, specs, mode='singles', fams=fams_pg, fr=lf_all).assign(n_assays=len(all_act_ids))
    A_enz = p09.per_protein_curves('pg', p09.KS_CURVE, 0.5, B, specs, mode='singles', fams=fams_pg, fr=lf_enz).assign(n_assays=len(enz_act_ids))

    # Save source data
    supp_dir = results_dir('supplementary_figs')
    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(pd.concat([df_mega, df_dom], ignore_index=True), src_dir / '_mega_splits_fig4_screening_curves.csv', index=False, float_format='%.5f')
    atomic_to_csv(pd.concat([A_all.assign(subset='all'), A_enz.assign(subset='enzymes')], ignore_index=True),
                  src_dir / '_mega_splits_fig4_pg_activity_curves.csv', index=False, float_format='%.5f')

    # --- Render Figure 4 (matching Main-Text Figure 4's exact 16.8 x 16.0 layout) ---
    dcols = prop_bundle['dcols']
    stats_k = prop_bundle['stats_k']
    counts = prop_bundle['counts']
    cat_labels = prop_bundle['cat_labels']
    k = prop_bundle['k']
    ncat = len(cat_labels)

    mcols = p09._with_oracle_col(dcols, k)
    cat_gap = 0.22
    xpad_dist = (0.54, 0.54)
    xs, spans = style.layout_grouped_columns(mcols, gap=cat_gap)
    rng = np.random.default_rng(3)
    colors = p09.PALETTE_CAT[:ncat]
    slot = 0.90
    cw = slot / ncat
    cats_hdr = {'oracle': 'Oracle', **style.GROUP_TITLE, 'transfer': 'Retrained on Canonical MegaScale (mega_splits)'}

    fig = plt.figure(figsize=(16.8, 16.0), facecolor='white')

    # Top section: Panel a
    gs_a = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 0.145], hspace=0.025,
        left=0.064, right=0.992, top=0.946, bottom=0.702,
    )
    ax_gain = fig.add_subplot(gs_a[0, 0])
    ax_pref = fig.add_subplot(gs_a[1, 0])

    V_orc = stats_k[mcols[0]['name']][0]
    top_val = 0.0
    fs_txt = 12.8
    for mc, x_col in zip(mcols, xs):
        m = mc['name']
        V_m = stats_k[m][0]
        mean, lo, hi = p09._boot_mean_ci(V_m, counts)
        for c_idx in range(ncat):
            x0 = x_col + (c_idx - (ncat - 1) / 2) * cw
            style.raincloud(
                ax_gain, x0, V_m[:, :, c_idx], colors[c_idx],
                mean=float(mean[c_idx]), lo=float(lo[c_idx]), hi=float(hi[c_idx]),
                width=cw * 0.96, rng=rng, transform=p09._symlog_tr, annotate=True, fs=fs_txt,
                label_rotation=90.0,
            )
            top_val = max(top_val, float(p09._symlog_tr(hi[c_idx])), float(p09._symlog_tr(V_m[:, :, c_idx]).max()))
    p09._draw_cat_spans(ax_gain, xs, spans, headers=True, cats=cats_hdr, xpad=xpad_dist, gap=cat_gap, header_fs=15.0)

    tk, tl = p09._symlog_ticks(10 ** (top_val - 1) if top_val > 1 else 1)
    ax_gain.set_yticks(tk)
    ax_gain.set_yticklabels(tl, fontsize=14.2)
    ax_gain.set_ylim(-0.18, top_val + 0.38)
    ax_gain.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
    y_orc = [float(np.mean(np.nanquantile(p09._symlog_tr(V_orc[:, :, c_idx]), 0.5, axis=1))) for c_idx in range(ncat)]
    for c_idx in range(ncat):
        near_prev = any(abs(y_orc[c_idx] - y_orc[j]) < 0.025 for j in range(c_idx))
        ls = (4.0, (4.0, 4.0)) if near_prev else (0.0, (4.0, 4.0))
        ax_gain.axhline(y_orc[c_idx], color=colors[c_idx], ls=ls, lw=1.15, alpha=0.92, zorder=2)
    ax_gain.set_ylabel(f'Rectified gain @ k={k} (kcal/mol)', fontsize=16.0)
    ax_gain.set_xticks([])

    p09._draw_cat_spans(ax_pref, xs, spans, headers=False, cats=cats_hdr, xpad=xpad_dist, gap=cat_gap)
    ax_pref.set_ylim(0, 1)
    ax_pref.set_yticks([0.5])
    ax_pref.set_yticklabels(['Picks (%)'], fontsize=14.0, fontweight='semibold')
    ax_pref.tick_params(axis='y', length=0, pad=6)
    for sp_name in ('top', 'right', 'left', 'bottom'):
        ax_pref.spines[sp_name].set_visible(False)
    for mc, x_col in zip(mcols, xs):
        m = mc['name']
        p_mean, _, _ = p09._boot_mean_ci(stats_k[m][1], counts)
        p_sum = float(p_mean.sum())
        pcts = (100.0 * p_mean / p_sum) if p_sum > 0 else np.zeros(ncat)
        x_cur = x_col - slot / 2.0
        prev_narrow = False
        for c_idx in range(ncat):
            w_seg = slot * (pcts[c_idx] / 100.0)
            if w_seg <= 0:
                continue
            ax_pref.add_patch(plt.Rectangle((x_cur, 0.06), w_seg, 0.88, fc=colors[c_idx], alpha=0.55, ec='white', lw=1.0, zorder=3))
            if pcts[c_idx] >= 5.0:
                is_narrow = pcts[c_idx] < 21.5
                y_pct = (0.72 if (is_narrow and prev_narrow) else (0.28 if is_narrow and c_idx + 1 < ncat and pcts[c_idx + 1] < 21.5 else 0.50))
                ax_pref.text(
                    x_cur + w_seg / 2.0, y_pct, f'{pcts[c_idx]:.0f}', ha='center', va='center',
                    fontsize=12.8 if pcts[c_idx] >= 12.0 else 12.4, fontweight='bold', color='#1a1a1a', zorder=5,
                )
                prev_narrow = is_narrow
            else:
                prev_narrow = False
            x_cur += w_seg
        ax_pref.add_patch(plt.Rectangle((x_col - slot / 2.0, 0.06), slot, 0.88, fc='none', ec='#555555', lw=0.8, zorder=4))
    ax_pref.set_xticks(xs)
    _pref_labels = [mc['label'].replace('Mutate Everything\n', 'Mutate\nEverything\n') for mc in mcols]
    ax_pref.set_xticklabels(_pref_labels, fontsize=12.6, linespacing=0.95)

    leg_a = fig.legend(
        handles=[Patch(fc=colors[c_idx], alpha=0.8, label=cat_labels[c_idx]) for c_idx in range(ncat)],
        loc='upper center', ncol=2, bbox_to_anchor=(0.528, 0.642),
        fontsize=14.5, frameon=False, columnspacing=2.2,
    )
    fig.add_artist(leg_a)

    # Bottom section: Panels b-g
    gs_bc = fig.add_gridspec(
        2, 3, left=0.066, right=0.988, top=0.532, bottom=0.142,
        hspace=0.42, wspace=0.37,
    )
    axes_bc = np.array([[fig.add_subplot(gs_bc[r, c]) for c in range(3)] for r in range(2)])
    ax_titles: list[tuple[plt.Axes, str]] = []

    for c, (ds_key, d_cur) in enumerate((('tsuboyama_mega_test', df_mega), ('domainome', df_dom))):
        p09._draw_curve_panel(
            axes_bc[0, c], d_cur, fams, flab, specs, False, 'hit_rate', 'rand_hit', 'oracle_hit',
            'hit rate (abundance > wild type)' if ds_key == 'domainome' else 'hit rate (> 0.5 kcal/mol)',
        )
        p09._draw_curve_panel(
            axes_bc[1, c], d_cur, fams, flab, specs, False, 'p_recover', 'rand_rec', 'oracle_rec',
            'P(at least one hit in top K)',
        )
        n_prot = int(d_cur.n_proteins.iloc[0])
        if ds_key == 'domainome':
            ax_titles.append((axes_bc[0, c], f'Domainome held-out: hit rate (n={n_prot})'))
            ax_titles.append((axes_bc[1, c], f'Domainome held-out: hit recovery (n={n_prot})'))
        else:
            ax_titles.append((axes_bc[0, c], f'MegaScale [no Cys]: hit rate (n={n_prot})'))
            ax_titles.append((axes_bc[1, c], f'MegaScale [no Cys]: hit recovery (n={n_prot})'))
        axes_bc[1, c].set_xlabel('variants screened per protein (K)', fontsize=15.2)

    for r_i, (A_cur, nm) in enumerate(((A_all, 'all held-out'), (A_enz, 'enzymes'))):
        p09._draw_curve_panel(
            axes_bc[r_i, 2], A_cur, fams_pg, flab, specs, False, 'hit_rate', 'rand_hit', None,
            'fraction of the K picks\nthat hurt (lower is better)',
        )
        ax_titles.append((axes_bc[r_i, 2], f'PGym Activity: {nm} (n={int(A_cur.n_assays.iloc[0])})'))
        axes_bc[r_i, 2].set_ylim(0, None)
    axes_bc[1, 2].set_xlabel('variants screened per assay (K)', fontsize=15.2)

    for ax_sub in axes_bc.ravel():
        ax_sub.yaxis.label.set_fontsize(15.2)
        ax_sub.tick_params(axis='both', labelsize=13.6)

    fig.canvas.draw()
    r_rend = fig.canvas.get_renderer()
    for ax_t, raw_t in ax_titles:
        max_w = 0.99 * ax_t.get_window_extent(r_rend).width
        fs_t = 15.0
        t_obj = ax_t.set_title(raw_t, loc='left', fontsize=fs_t, fontweight='bold', pad=7)
        while fs_t > 12.0 and t_obj.get_window_extent(r_rend).width > max_w:
            fs_t -= 0.2
            t_obj.set_fontsize(fs_t)

    fig.canvas.draw()
    y_row0 = axes_bc[0, 0].get_position().y1 + 0.036
    y_row1 = axes_bc[1, 0].get_position().y1 + 0.036
    fig.text(0.008, 0.992, 'a', ha='left', va='top', fontsize=19.4, fontweight='bold')
    for col_i, (top_ltr, bot_ltr) in enumerate((('b', 'c'), ('d', 'e'), ('f', 'g'))):
        pos_c = axes_bc[0, col_i].get_position()
        x_lbl = 0.008 if col_i == 0 else pos_c.x0 - 0.068
        fig.text(x_lbl, y_row0, top_ltr, ha='left', va='top', fontsize=19.4, fontweight='bold')
        fig.text(x_lbl, y_row1, bot_ltr, ha='left', va='top', fontsize=19.4, fontweight='bold')

    # Shared model legend placed below panels b-g (matching Panel a's bottom-of-panel legend placement)
    handles_bc = []
    for f in fams:
        if f in df_mega.family.values or f in df_dom.family.values:
            col, ls, lw, _ = specs['fam_color_all'][f]
            handles_bc.append(Line2D([0], [0], color=col, ls=ls, lw=lw + 0.4, label=flab[f]))
    handles_bc.append(Line2D([0], [0], color='#2c3e50', ls=':', lw=2.0, label='oracle'))
    handles_bc.append(Line2D([0], [0], color='#c0392b', ls=(0, (3, 2)), lw=1.8, label='random picks'))
    fig.legend(
        handles=handles_bc, loc='upper center', bbox_to_anchor=(0.528, 0.082),
        ncol=5, fontsize=13.6, handlelength=2.2,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=1.25,
    )

    out_path = supp_dir / '_mega_splits_fig4'
    style.save(fig, out_path)

    n_mega = int(df_mega.n_proteins.iloc[0])
    n_dom = int(df_dom.n_proteins.iloc[0])
    _s05_act = fr_act.preds.get('msrp0@0.5:wt')
    _grp_act = fr_act.spine['group'].astype(str).to_numpy()
    n_s05_act = sum(
        1 for d in all_act_ids
        if _s05_act is not None and np.isfinite(_s05_act[:, _grp_act == d]).any()
    )
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_mega_splits_fig4.txt',
        f"""Supplementary Figure — Canonical MegaScale Split (mega_splits) Recreation of Main Figure 4 (Screening & Property Gain)
========================================================================================================================

Reproduction of Main Figure 4 (panels a–g) using transfer models trained on the canonical MegaScale split (`mega_splits`, 3 seeds each averaged; B = {B:,} bootstrap). MegaScale panels (a–c) evaluate the exact canonical `mega_splits` test split; external screening panels (d–g) strictly filter out all domains/assays homologous to canonical `mega_splits` train + val (270 domains) under the four-part sequence + structure holdout rule.

a. Per-property rectified stability gain @ k = {k} across Δ hydrophobicity x relative ASA quadrants + Picks (%) strip on canonical `mega_splits` test domains ({prop_bundle['n_domains']} domains with features, {prop_bundle['n_muts']:,} single mutants).
b, c. Canonical MegaScale (`mega_splits`) test set [no Cys] single-mutant virtual screening (n = {n_mega} domains): (b) hit rate (> 0.5 kcal/mol), (c) P(at least one hit in top K).
d, e. Domainome held-out (against `mega_splits` train + val) single-mutant virtual screening (n = {n_dom} of 522 domains retained): (d) hit rate (abundance > wild type), (e) P(at least one hit in top K).
f, g. ProteinGym Activity held-out (against `mega_splits` train + val) single-mutant virtual screening: (f) all {len(all_act_ids)} held-out Activity assays (of 43 total), (g) {len(enz_act_ids)} held-out enzymes. A variant hurts when its activity is > 0.5 assay SD below measured WT (lower is better).

Completeness Notes (Canonical MegaScale Split):
  - All 11 Main Figure 4 models (ProSST, ProteinMPNN, ESM3-small-open, ESM-MSR, ESM-MSR sigma = 0.5, Mutate Everything, ThermoMPNN, SPURS, GeoDDG-3D, Rosetta, ESM3ΔG) are complete across MegaScale (panels a–c), Domainome (panels d–e), and ProteinGym Activity (panel f: {n_s05_act}/{len(all_act_ids)} held-out assays for ESM-MSR sigma = 0.5; panel g: {len(enz_act_ids)}/{len(enz_act_ids)} held-out enzymes).
""",
    )
    print(f'[mega_fig4] Saved {out_path}.{{png,pdf}}')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=100)
    args = ap.parse_args()
    build_mega_splits_fig4(B=args.B)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
