#!/usr/bin/env python3
"""Pipeline p05: Main-text Figure 3 composite, thermostability & ProteinGym summaries, and ESM-MSR vs ESM3dG.

Consolidates:
  - 01_summary.py                  -> results/06_summary/{pg_categories, pg_categories_per_scaffold, thermostability_sets, thermostability_sets.csv}
                                      and results/00_main_text_figs/figure3.{png,pdf}
  - 01b_thermostability_pvalues.py -> results/06_summary/{thermostability_sets_pvalues.{csv,md}, thermostability_sets_best.csv, thermostability_sets_msr_heads.csv}
  - 22_esm_msr_vs_esm3dg.py        -> results/99_misc/esm_msr_vs_esm3dg/esm_msr_vs_esm3dg.{csv,md,png,pdf}

Key methodological fixes vs legacy scripts:
  - Calls msr_analysis.proteingym.{load_sigma_pgym, sigma_delta_pvalues, draw_property_sigma_panel} directly (zero importlib).
  - Never mutates registry.MODELS in place; uses local label overrides.
  - Fixes 22_esm_msr_vs_esm3dg.py KeyError ('pg:esm3dg' -> 'ESM3ΔG' via load_all_models_pgym) and resamples ESM-MSR seeds jointly with assays.
"""
from __future__ import annotations

import multiprocessing as mp
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.boot import bootstrap_rho, ci
from msr_analysis.common import out_dir
from msr_analysis.data import Frame, load_frame
from msr_analysis.external import EXT_ORDER, fresh_frames, model_key_for_dataset, seed_frame
from msr_analysis.heldout import flags as heldout_flags
from msr_analysis.paths import REFERENCE, TASKS, atomic_to_csv, atomic_write_text, csv_meets_min_B, results_dir
from msr_analysis.proteingym import (
    PG_CATEGORIES,
    boot_pgym_categories,
    draw_property_sigma_panel,
    load_all_models_pgym,
    load_sigma_pgym,
    sigma_delta_pvalues,
)
from msr_analysis.registry import DMS3, LABEL, MODELS
from msr_analysis.stats import bonferroni, boot_pvalue, fmt_p, holm

from . import base_parser, resolve_b

STAGE = 'summary_main'
DESCRIPTION = 'Main-text Figure 3 composite, thermostability & ProteinGym category summaries, ESM-MSR vs ESM3dG'

MODEL_ORDER = list(M.ordered(M.UNIFIED + ['ESM-MSR σ=0.5']))
HOLLOW_DOMAINOME = [m for m in MODEL_ORDER if M.BY_NAME[m].two_versions]
INFERRED = {'MGnify': 'MGnify Inferred\nDDGs', 'Rocklin designs': 'Rocklin Designs\nInferred DDGs'}
INFERRED_MODEL = {
    'ESM-MSR': 'ESM-MSR', 'ESM-MSR σ=0.5': 'ESM-MSR σ=0.5',
    'SPURS': 'SPURS', 'ThermoMPNN': 'ThermoMPNN',
    'ProteinMPNN': 'ProteinMPNN', 'ProSST': 'ProSST', 'ESM3-small-open': 'ESM3-small-open',
    'GeoDDG-3D': 'GeoDDG-3D', 'ESM3dG': 'ESM3ΔG', 'MutateEverything': 'MutateEverything',
    'Rosetta': 'Rosetta',
}
MIN_COVERAGE = 0.8
EXCLUDE_THERMO = {'s571', 'ptmuld', 'm1261'}
THERMO_NOTE = (
    'Seeds 1-3 averaged for the retrained models (seeds resampled with the draws); 95% mutation-level bootstrap. '
    'Singles models on the single-mutant sets, models trained with doubles on PTMUL and M1261 (ThermoMPNN additive; Rosetta Cartesian ddG throughout). '
    'Hollow markers: singles / additive models (ProSST WT-view throughout, ESM3-small-open Masked singles, ESM-MSR WT-view, Mutate Everything Stage 1, ThermoMPNN, SPURS single); '
    'filled: multi-mutant models (ESM3-small-open Indep. masking, ESM-MSR Dual-view, Mutate Everything Stage 2, SPURS-multi) and models with one version (ProteinMPNN uses N decoding orders for N mutations across 3 stochastic decoding-order replicate seeds). '
    'SPURS is the retrain with the trained adapter. Sets ordered by the performance of ESM-MSR (mean of seeds 1-3), highest first. '
    'Red ring = documented training overlap (GeoDDG-3D, ESM3ΔG; leak audit; '
    'labels show most severe overlap tier & share: M = exact mutations, m = constituent singles, P = same protein, H = close homolog, train src = training data source).'
)


# ----------------------------------------------------------------------------------------------
# 1. Summary figures & Figure 3 (01_summary.py)
# ----------------------------------------------------------------------------------------------
def _inferred_models(pooled: bool = False, B: int | None = None) -> dict:
    f = results_dir('mgnify', create=False) / ('mgnify_models_pooled.csv' if pooled else 'mgnify_models_per_scaffold.csv')
    if B is not None and not csv_meets_min_B(f, B):
        if not pooled:
            from . import p04_mgnify_rocklin as p04

            print(f'[p05] Refreshing {f.name} at B={B:,} (missing or B < {B:,})')
            p04.refresh_per_scaffold_models(B=B)
        elif f.exists():
            print(f'[p05] Warning: {f.name} is missing B or has B < {B:,}; run p04 --B {B} to refresh pooled MGnify/Rocklin CIs.')
    if not f.exists():
        return {}
    out: dict = {}
    for r in pd.read_csv(f).itertuples():
        if r.model in INFERRED_MODEL and r.coverage >= MIN_COVERAGE:
            out.setdefault(r.dataset, (int(r.n_set), {}))[1][INFERRED_MODEL[r.model]] = (
                float(r.rho), float(r.lo), float(r.hi),
                int(r.n_variants if pooled else r.n_scaffolds),
                float(r.coverage), bool(getattr(r, 'overlap', False)),
            )
    return out


def _read_pg_summary_df(B: int) -> tuple[pd.DataFrame, int, int, str]:
    pg_dir = results_dir('proteingym', create=False)
    sum_p = pg_dir / 'pg_summary.csv' if (pg_dir / 'pg_summary.csv').exists() else pg_dir / 'pg_summary_tsu.csv'
    sig_p = pg_dir / 'pg_sigma_summary.csv' if (pg_dir / 'pg_sigma_summary.csv').exists() else pg_dir / 'pg_sigma_summary_tsu.csv'
    if csv_meets_min_B(sum_p, B) and csv_meets_min_B(sig_p, B):
        R = pd.concat([pd.read_csv(sum_p), pd.read_csv(sig_p)], ignore_index=True)
        R = R[R['model'] != 'ESM-MSR σ=1']
    else:
        from . import p03_proteingym as p03

        print(f'[p05] Refreshing pg_summary.csv & pg_sigma_summary.csv at B={B:,} (missing or B < {B:,})')
        R_uni, R_sig = p03.refresh_pg_summary_tables(B=B, refresh=False)
        R = pd.concat([R_uni, R_sig], ignore_index=True)
        R = R[R['model'] != 'ESM-MSR σ=1']

    note_file = pg_dir / 'pg_sigma_note.txt'
    if note_file.exists():
        toks = note_file.read_text().split()[::2][:2]
        k05, n_mm = int(toks[0]), int(toks[1])
    else:
        k05, n_mm = 30, 30

    tsu_note_f = pg_dir / 'pg_tsu_note.txt'
    tsu_note = tsu_note_f.read_text().strip() if tsu_note_f.exists() else '41 homologous ProteinGym assays and 86 homologous Domainome domains'
    return R, k05, n_mm, tsu_note


def _megascale_test_panel_b(B: int) -> tuple[dict[str, float], dict[str, tuple[float, float]], int, int]:
    """Compute per-domain mean Spearman's rho and 95% domain x seed CIs on Homology-Restricted MegaScale test
    for all Figure 3b models (including ESM-MSR σ=0.5 and ESM3ΔG, which is omitted from Fig. 1 due to H 41% overlap).
    Uses deployed readouts (singles-on-singles, doubles-on-doubles; ProSST canonical WT-view additive)."""
    import pickle
    from msr_analysis.paths import CACHE
    from msr_analysis.stats import boot_domain_seeds, make_domain_seed_draws
    from pipelines._tsu_common import load_tsu_test_frame, per_library, rho_fn

    fr_clean, _ = load_tsu_test_frame(split='capped')
    with open(CACHE / 'frame_tsuboyama_capped_test.pkl', 'rb') as f:
        fr_raw = pickle.load(f)

    use = fr_clean.spine['use'].to_numpy()
    is_dbl = fr_clean.spine['n_mut'].to_numpy() >= 2

    def _comp(fr_src: Frame, k_s: str, k_d: str) -> np.ndarray:
        out = fr_src.preds[k_s].copy()
        out[:, is_dbl] = fr_src.preds[k_d][:, is_dbl]
        return out

    preds = {
        'ProSST': fr_clean.preds['prosst'],
        'ProteinMPNN': fr_clean.preds['pmpnn'],
        'ESM3-small-open': _comp(fr_clean, 'msrrel@0:wt', 'msrrel@0:comb'),
        'ESM-MSR σ=0.5': _comp(fr_raw, 'msrp0@0.5:wt', 'msrp0@0.5:comb'),
        'ESM-MSR': _comp(fr_clean, 'msrp0:wt', 'msrp0:comb'),
        'MutateEverything': _comp(fr_clean, 'me1', 'me2'),
        'ThermoMPNN': _comp(fr_clean, 'tmpnn', 'tmpnnd'),
        'SPURS': _comp(fr_clean, 'spurs', 'spursm'),
        'GeoDDG-3D': fr_clean.preds['geoddg'],
        'Rosetta': fr_clean.preds['rosetta'],
        'ESM3ΔG': fr_raw.preds['esm3dg'],
    }
    fr_all = Frame('tsu_capped_test', fr_clean.spine, preds)
    vmap = {m: per_library(fr_all, m, use, rho_fn, 3) for m in preds}
    common_d = sorted(set.intersection(*(set(v.index) for v in vmap.values())))
    d_cnt, _ = make_domain_seed_draws(len(common_d), B=B, seed=101, seed_counts=(3,))
    pts: dict[str, float] = {}
    cis_out: dict[str, tuple[float, float]] = {}
    for m, df_v in vmap.items():
        arr = df_v.reindex(common_d).to_numpy(float)
        pt, reps = boot_domain_seeds(arr, B=B, seed=101, counts=d_cnt, family=m)
        pts[m] = float(pt)
        lo_v, hi_v = ci(reps)
        cis_out[m] = (float(lo_v), float(hi_v))
    return pts, cis_out, len(common_d), int(use.sum())


def _pg_prepare(B: int, pooled: bool = True, sigma_cache: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> dict:
    R, k05, n_mm, tsu_note = _read_pg_summary_df(B=B)
    label_overrides = {
        'Rosetta': 'Rosetta',
        'ESM-MSR': 'ESM-MSR σ = 1.0',
        'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5' + ('' if k05 == n_mm else f' (combined on {k05} of {n_mm})'),
        'ESM3-small-open': 'ESM3-small-open',
    }
    fl = heldout_flags()
    n_fl = {d: (int(g['homologous'].sum()), len(g)) for d, g in fl.groupby('dataset')}
    n_pg = int(R[(R['model'] == 'ESM-MSR') & (R['column'] == 'PG avg')]['n_dms'].iloc[0])
    n_dom = int(R[(R['model'] == 'ESM-MSR') & (R['column'] == 'Domainome')]['n_dms'].iloc[0])
    note = (
        'Held-out = not a homolog of the training set under the rule that built the Homology-Restricted MegaScale split '
        '(any of: MMseqs2 E-value ≤ 1e-3, identity > 0.40 over the shorter sequence, Foldseek E-value ≤ 1e-3, Foldseek TM-score > 0.70, '
        'against the capped training libraries; the same four-part filter for every set); left out: '
        + tsu_note
        + f' ({n_pg} ProteinGym assays and {n_dom} domains remain); MGnify {n_fl["mgnify"][0]:,} of {n_fl["mgnify"][1]:,} scaffolds '
        f'and Rocklin designs {n_fl["rocklin_denovo"][0]} of {n_fl["rocklin_denovo"][1]:,}.\n'
        'Seeds 1-3 averaged for the retrained models. Singles versions on singles assays / Domainome; doubles versions on PGym multi-mutants '
        '(Mutate Everything Stage 1 / Stage 2; ThermoMPNN additive / -D on doubles; SPURS single / SPURS-multi). Rosetta: 3-iteration Cartesian ΔΔG on PGym singles and Rocklin designs (no Domainome or MGnify).'
    )

    table = {(r.column, r.model): r.value for r in R.itertuples()}
    cis = {(r.column, r.model): (r.lo, r.hi) for r in R.itertuples()}
    cols = ['PG avg', 'Domainome']
    col_labels = [f'ProteinGym avg.\n({n_pg} held-out assays)', f'Domainome avg.\n({n_dom} held-out domains)']
    inf = _inferred_models(pooled, B=B)
    extra = [(INFERRED[d], inf[d][0], inf[d][1]) for d in INFERRED if d in inf]
    extra_groups = [f'x{i}' for i in range(len(extra))]
    extra_labels = [
        (f'{n.split(chr(10))[0].split()[0]} Pooled\n({round(k / 1000):,}k variants)' if pooled else f'{n.split(chr(10))[0].split()[0]} avg.\n({k:,} held-out WTs)')
        for n, k, _ in extra
    ]
    groups = extra_groups + cols
    labels = extra_labels + col_labels
    rings = set()
    for i, (_, _, vals) in enumerate(extra):
        for m, v in vals.items():
            table[(f'x{i}', m)], cis[(f'x{i}', m)] = v[0], (v[1], v[2])
            if v[5]:
                rings.add((f'x{i}', m))
    # Harmonize Panel b training-overlap rings with SI Table S5 (>=0.5% M/m/P/H rule):
    # GeoDDG-3D overlaps MGnify, Rocklin, ProteinGym (GeoFitness), and Domainome (clean h.07 on HR MegaScale test);
    # ESM3ΔG overlaps all five Panel b benchmarks.
    for g_ov, m_ov in (
        ('x0', 'GeoDDG-3D'), ('x0', 'ESM3ΔG'),
        ('x1', 'GeoDDG-3D'), ('x1', 'ESM3ΔG'),
        ('PG avg', 'GeoDDG-3D'), ('PG avg', 'ESM3ΔG'),
        ('Domainome', 'GeoDDG-3D'), ('Domainome', 'ESM3ΔG'),
    ):
        if (g_ov, m_ov) in table:
            rings.add((g_ov, m_ov))
    hollow = {('Domainome', m) for m in HOLLOW_DOMAINOME} | {('PG avg', 'ProSST')} | {(g, 'ProSST') for g in extra_groups}
    if not pooled:
        ms_pts, ms_cis, n_ms_dom, _n_ms_var = _megascale_test_panel_b(B=max(B, 10_000))
        for m, v in ms_pts.items():
            table[('MegaScale', m)] = v
            cis[('MegaScale', m)] = ms_cis[m]
        groups = ['MegaScale'] + groups
        labels = [f'MegaScale test\n({n_ms_dom} held-out domains)'] + labels
        rings.add(('MegaScale', 'ESM3ΔG'))
        hollow.add(('MegaScale', 'ProSST'))

    if sigma_cache is not None:
        t_all, Rp = sigma_cache
    else:
        t_held, per_seed_held = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
        b_sig = B
        Rp = sigma_delta_pvalues(t_held, per_seed_dep=per_seed_held, B=b_sig, seed=3)
        t_all, _ = load_sigma_pgym(heldout=False, drop_large=False, include_fallback_small=True)

    mm_note = (
        f'ESM-MSR σ = 1.0 and σ = 0.5 are read as deployed (Dual-view on the {n_mm} ProteinGym assays with multi-mutants, WT-view on singles assays); '
        'ESM3-small-open uses independent-masked true zero-shot scoring (Masked singles on singles assays, Indep. masking on multi-mutant assays; '
        'Domainome has no multi-mutants, so two-version models use their hollow singles versions). '
        'Right panel: the same readout per ProteinGym assay versus canonical independent-masked ESM3-small-open (per_res_plddt = 1.0, calibration disabled; one dot per assay; '
        'grey thin x = assays homologous to the training set, drawn but left out of the box, median, mean, header counts, and p-values; '
        'box = IQR, thick line = median with its value, thin line = UniProt-grouped mean; '
        'p under the ticks: two-sided uncorrected bootstrap over UniProt units & seeds testing H0: mean Δρ = 0, B = 1,000).'
    )
    note += '\n' + mm_note
    if extra:
        part = [f'{m} on {n.replace(chr(10), " ")} ({v[3]:,} of {k:,} {"variants" if pooled else "scaffolds"})' for n, k, vals in extra for m, v in vals.items() if v[4] < 0.999]
        how = (
            "one Spearman's ρ over all measured variants of the set (seeds 1-3 averaged), whiskers resample mutations & seeds; "
            'all calibrated kcal/mol ΔΔG models are read on the shared observed Tobit-linked scale h(ΔG_wt + ΔΔG_hat) − ΔG_wt, '
            'uncalibrated zero-shot log-odds models raw'
            if pooled else
            "mean over WTs of per-WT Spearman's ρ (≥ 10 measured variants), seeds 1-3 averaged, whiskers resample WTs & seeds"
        )
        note += (
            '\nMGnify and Rocklin Designs Inferred DDGs: ' + how + '. Deployed single/multi-mutant versions are read '
            '(ESM-MSR WT-view on singles + Dual-view on multi; SPURS single + SPURS-multi; ThermoMPNN + ThermoMPNN-D; '
            'Mutate Everything Stage 1 + Stage 2; ProteinMPNN [N decoding orders for N mutations across 3 stochastic decoding-order replicate seeds]); '
            'ProSST uses canonical WT-view (hollow); ESM3-small-open uses independent masking; '
            'red open rings mark documented training overlap (GeoDDG-3D, ESM3ΔG; SI Table S5).'
            + (' Models scored on part of a set only: ' + '; '.join(part) + '.' if part else '')
        )
    return dict(
        pooled=pooled, groups=groups, cols=cols, labels=labels, table=table, cis=cis,
        hollow=hollow, rings=rings, extra=extra, t_all=t_all, Rp=Rp, note=note,
        label_overrides=label_overrides,
    )


def _overlap_short_labels(*, pooled_mgnify: bool = False) -> dict[tuple[str, str], str]:
    """Return ``(dataset, model_display) -> '<tier> <pct>'`` for overlap tiers in leak_audit_matrix.csv."""
    df = pd.read_csv(REFERENCE / 'leak_audit_matrix.csv')
    model_map = {'GeoDDG-3D': 'GeoDDG-3D', 'ESM3dG': 'ESM3ΔG'}
    sup_to_col = {
        '#': ('M', 'exact'),
        'ᴹ': ('M', 'exact'),
        'ᵐ': ('m', 'constituent'),
        'ᴾ': ('P', 'P'),
        'ᴴ': ('H', 'H'),
        'ʰ': ('h', 'h'),
    }

    def _fmt_pct(val: float) -> str:
        return f'{val:.0f}%' if val >= 0.95 else f'{val:.1f}%'

    def _row_pcts(raw_m: str, ds_name: str) -> dict[str, float] | None:
        sub = df[(df['model'] == raw_m) & (df['dataset'] == ds_name)]
        if sub.empty:
            return None
        r = sub.iloc[0]
        n_val = float(r['n'])
        if not np.isfinite(n_val) or n_val <= 0:
            return None
        return {
            'M': 100.0 * float(r['exact']) / n_val,
            'm': 100.0 * float(r['constituent']) / n_val,
            'P': 100.0 * float(r['P']) / n_val,
            'H': 100.0 * float(r['H']) / n_val,
        }

    out: dict[tuple[str, str], str] = {}
    for raw_m, disp_m in model_map.items():
        for r in df[df['model'] == raw_m].itertuples():
            sup = str(getattr(r, 'sup', '') or '').strip()
            n_val = float(r.n) if np.isfinite(r.n) and r.n > 0 else np.nan
            if sup not in sup_to_col or not np.isfinite(n_val):
                continue
            code, col = sup_to_col[sup]
            pct = 100.0 * float(getattr(r, col)) / n_val
            lbl = f'{code} {_fmt_pct(pct)}'
            if code in ('M', 'm') and hasattr(r, 'P'):
                pct_p = 100.0 * float(getattr(r, 'P')) / n_val
                if pct_p >= 10.0:
                    lbl = f'{lbl}, P {pct_p:.0f}%'
            out[(str(r.dataset), disp_m)] = lbl

    # Panel b mappings harmonized with SI Table S5 (>= 0.5% M/m/P/H rule) and leak_audit_matrix.csv:
    # - MegaScale test (tsu_capped_test): GeoDDG-3D is clean (h.07); ESM3ΔG is H 41%.
    out[('MegaScale', 'ESM3ΔG')] = out.get(('tsu_capped_test', 'ESM3ΔG'), 'H 41%')

    # - MGnify (x0): per-WT >=10 subset (mgnify_hr_heldout_ge10) vs all held-out pooled (mgnify_hr_heldout)
    mg_ds = 'mgnify_hr_heldout' if pooled_mgnify else 'mgnify_hr_heldout_ge10'
    mg_geo = _row_pcts('GeoDDG-3D', mg_ds)
    out[('x0', 'GeoDDG-3D')] = f'H {_fmt_pct(mg_geo["H"])}' if mg_geo else ('H 14%' if pooled_mgnify else 'H 25%')
    mg_e3 = _row_pcts('ESM3dG', mg_ds)
    if mg_e3:
        m_lbl = f'{mg_e3["M"]:.1f}%' if (not pooled_mgnify and mg_e3['M'] < 10.0) else _fmt_pct(mg_e3['M'])
        out[('x0', 'ESM3ΔG')] = f'M {m_lbl},\nP {_fmt_pct(mg_e3["P"])}'
    else:
        out[('x0', 'ESM3ΔG')] = 'M 54%,\nP 46%' if pooled_mgnify else 'M 2.5%,\nP 97%'

    # - Rocklin Designs (x1; rocklin_hr_heldout): GeoDDG-3D H 6%, ESM3ΔG H 1%
    rk_geo = _row_pcts('GeoDDG-3D', 'rocklin_hr_heldout')
    rk_e3 = _row_pcts('ESM3dG', 'rocklin_hr_heldout')
    out[('x1', 'GeoDDG-3D')] = f'H {_fmt_pct(rk_geo["H"])}' if rk_geo else 'H 6%'
    out[('x1', 'ESM3ΔG')] = f'H {_fmt_pct(rk_e3["H"])}' if rk_e3 else 'H 1%'

    # - ProteinGym (PG avg; 176 HR held-out assays, proteingym_hr_heldout):
    #   GeoDDG-3D GeoFitness encoder pretrained on 74 DMS assays (Table S5); ESM3ΔG H 0.8%
    out[('PG avg', 'GeoDDG-3D')] = 'P (GeoFit.)'
    pg_e3 = _row_pcts('ESM3dG', 'proteingym_hr_heldout')
    out[('PG avg', 'ESM3ΔG')] = f'H {_fmt_pct(pg_e3["H"])}' if pg_e3 else 'H 0.8%'

    # - Domainome (domainome_low_id / 436 held-out domains): GeoDDG-3D P 6%, H 31%; ESM3ΔG P 0.6%, H 14%
    for raw_m, disp_m, fb in (
        ('GeoDDG-3D', 'GeoDDG-3D', 'P 6%,\nH 31%'),
        ('ESM3dG', 'ESM3ΔG', 'P 0.6%,\nH 14%'),
    ):
        dom_p = _row_pcts(raw_m, 'domainome_low_id')
        if dom_p and dom_p['P'] >= 0.5 and dom_p['H'] >= 10.0:
            out[('Domainome', disp_m)] = f'P {_fmt_pct(dom_p["P"])},\nH {_fmt_pct(dom_p["H"])}'
        elif dom_p and dom_p['P'] >= 0.5:
            out[('Domainome', disp_m)] = f'P {_fmt_pct(dom_p["P"])}'
        else:
            out[('Domainome', disp_m)] = fb
    return out


def _annotate_panel_b_ring_label(
    ax,
    g: str,
    m: str,
    x_pt: float,
    y_pt: float,
    lo_ci: float,
    hi_ci: float,
    lbl: str,
    *,
    fontsize: float = 6.6,
) -> None:
    """Place a Panel b training-overlap label cleanly with leader sticks where needed to avoid all collisions."""
    lo_v = lo_ci if np.isfinite(lo_ci) else y_pt
    hi_v = hi_ci if np.isfinite(hi_ci) else y_pt
    arrow_kw = dict(arrowstyle='-', color=style.RING, lw=0.95, alpha=0.82, shrinkA=2.0, shrinkB=7.2)
    box_kw = dict(fc='white', ec='none', alpha=0.80, pad=0.32)

    if (g, m) == ('x0', 'ESM3ΔG'):
        # Open upper-center of MGnify column, cleanly below the 3-column upper legend
        ax.annotate(
            lbl, (x_pt, y_pt), xytext=(x_pt - 0.24, hi_v + 0.082), textcoords='data',
            ha='center', va='bottom', fontsize=fontsize, fontweight='semibold', color=style.RING,
            linespacing=0.95, arrowprops=arrow_kw, bbox=box_kw, zorder=8,
        )
    elif (g, m) == ('x0', 'GeoDDG-3D'):
        # Wide-open space directly below GeoDDG-3D on MGnify
        ax.text(
            x_pt, lo_v - 0.036, lbl, ha='center', va='top',
            fontsize=fontsize, fontweight='semibold', color=style.RING, zorder=8,
            linespacing=0.95, bbox=box_kw,
        )
    elif (g, m) == ('x1', 'ESM3ΔG'):
        # Above ESM3ΔG on Rocklin, cleanly below p_IUT box and legend
        ax.text(
            x_pt - 0.02, hi_v + 0.028, lbl, ha='center', va='bottom',
            fontsize=fontsize, fontweight='semibold', color=style.RING, zorder=8,
            linespacing=0.95, bbox=box_kw,
        )
    elif (g, m) == ('x1', 'GeoDDG-3D'):
        # Below-left of GeoDDG-3D in open space of Rocklin column (clears Rosetta at x+0.084, y~0.16)
        ax.annotate(
            lbl, (x_pt, y_pt), xytext=(x_pt - 0.16, 0.122), textcoords='data',
            ha='center', va='top', fontsize=fontsize, fontweight='semibold', color=style.RING,
            linespacing=0.95, arrowprops=arrow_kw, bbox=box_kw, zorder=8,
        )
    elif (g, m) == ('PG avg', 'GeoDDG-3D'):
        # Open space above ProteinGym GeoDDG-3D, centered cleanly inside the ProteinGym column
        ax.annotate(
            lbl, (x_pt, y_pt), xytext=(x_pt - 0.12, 0.575), textcoords='data',
            ha='center', va='bottom', fontsize=fontsize, fontweight='semibold', color=style.RING,
            linespacing=0.95, arrowprops=arrow_kw, bbox=box_kw, zorder=8,
        )
    elif (g, m) == ('PG avg', 'ESM3ΔG'):
        # Directly below ProteinGym ESM3ΔG, nudged slightly left to clear column border
        ax.text(
            x_pt - 0.04, lo_v - 0.034, lbl, ha='center', va='top',
            fontsize=fontsize, fontweight='semibold', color=style.RING, zorder=8,
            linespacing=0.95, bbox=box_kw,
        )
    elif (g, m) == ('Domainome', 'GeoDDG-3D'):
        # Wide-open space below Domainome GeoDDG-3D, nudged left to clear right edge
        ax.annotate(
            lbl, (x_pt, y_pt), xytext=(x_pt - 0.13, lo_v - 0.045), textcoords='data',
            ha='center', va='top', fontsize=fontsize, fontweight='semibold', color=style.RING,
            linespacing=0.95, arrowprops=arrow_kw, bbox=box_kw, zorder=8,
        )
    elif (g, m) == ('Domainome', 'ESM3ΔG'):
        # Open space above Domainome ESM3ΔG, cleanly above all Domainome markers and inside right edge
        ax.annotate(
            lbl, (x_pt, y_pt), xytext=(x_pt - 0.17, max(hi_v + 0.058, 0.610)), textcoords='data',
            ha='center', va='bottom', fontsize=fontsize, fontweight='semibold', color=style.RING,
            linespacing=0.95, arrowprops=arrow_kw, bbox=box_kw, zorder=8,
        )
    elif g == 'MegaScale':
        ax.text(
            x_pt, hi_v + 0.026, lbl, ha='center', va='bottom',
            fontsize=fontsize, fontweight='semibold', color=style.RING, zorder=8,
            linespacing=0.95, bbox=box_kw,
        )
    else:
        ax.text(
            x_pt, lo_v - 0.030, lbl, ha='center', va='top',
            fontsize=fontsize, fontweight='semibold', color=style.RING, zorder=8,
            linespacing=0.95, bbox=box_kw,
        )


def _draw_pg_left(
    ax,
    pg: dict,
    ylim=(0.04, 1.0),
    *,
    leg_loc: str = 'upper center',
    leg_anchor=(0.5, 0.995),
    ncol_leg: int = 3,
    leg_fs: float = 7.6,
) -> None:
    groups = pg['groups']
    style_ov = {k: {'label': v} for k, v in pg['label_overrides'].items()}
    style.dot_panel(
        ax, groups, MODEL_ORDER, pg['table'], pg['cis'],
        highlight=['ESM-MSR', 'ESM-MSR σ=0.5'], highlight_scale=1.05, hollow=pg['hollow'],
        ylabel=r"Spearman's $\rho$" if pg['pooled'] else "Spearman's ρ\n(mean over WTs / assays / domains)",
        xlabels=pg['labels'], rot=0, size=5.4, spread=0.84, ylim=ylim, style_overrides=style_ov,
    )
    if pg['pooled'] and len(groups) > len(pg['cols']):
        ax.axvline(len(pg['extra']) - 0.5, color='#999999', lw=0.95, ls='--', zorder=2)
    offs_all = np.linspace(-0.42, 0.42, len(MODEL_ORDER))
    ov_labels = _overlap_short_labels(pooled_mgnify=bool(pg.get('pooled', False)))
    for (g, m) in sorted(pg.get('rings', ()), key=lambda k: MODEL_ORDER.index(k[1])):
        x_pt = groups.index(g) + offs_all[MODEL_ORDER.index(m)]
        y_pt = pg['table'][(g, m)]
        ax.plot(x_pt, y_pt, marker='o', ms=11.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)
        lbl = ov_labels.get((g, m))
        if lbl:
            lo_ci, hi_ci = pg['cis'].get((g, m), (y_pt, y_pt))
            _annotate_panel_b_ring_label(ax, g, m, x_pt, y_pt, lo_ci, hi_ci, lbl, fontsize=6.6)
    hs = [
        Line2D([0], [0], label=pg['label_overrides'].get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.8))
        for m in MODEL_ORDER
    ]
    if pg.get('rings'):
        hs.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label='training overlap (GeoDDG-3D, ESM3ΔG)'))
    grey_v = '#555555'
    hs += [
        Line2D([0], [0], marker='s', ms=6.8, mfc=grey_v, mec=grey_v, ls='none', label='filled: singles + multi models'),
        Line2D([0], [0], marker='s', ms=6.8 * style.HOLLOW_SIZE, mfc='white', mec=grey_v, mew=style.HOLLOW_MEW, ls='none', label='hollow: singles / additive only'),
    ]
    ax.legend(
        handles=hs, loc=leg_loc, bbox_to_anchor=leg_anchor, ncol=ncol_leg, fontsize=leg_fs,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.60, handletextpad=0.22, borderpad=0.30, labelspacing=0.26,
    )


def _draw_pg_subset(
    ax,
    pg: dict,
    subset_groups: list[str],
    *,
    ylim=(0.04, 1.0),
    ncol_leg: int = 3,
    leg_loc: str = 'upper center',
    leg_anchor=(0.5, 0.995),
    leg_fs: float = 7.2,
) -> None:
    """Draw a subset of Panel 3b/3e held-out benchmarks (e.g. MGnify+Rocklin or ProteinGym+Domainome)."""
    idx_map = {g: i for i, g in enumerate(pg['groups'])}
    sub_labels = [pg['labels'][idx_map[g]] for g in subset_groups]
    sub_table = {(g, m): v for (g, m), v in pg['table'].items() if g in subset_groups}
    sub_cis = {(g, m): v for (g, m), v in pg['cis'].items() if g in subset_groups}
    sub_hollow = {(g, m) for (g, m) in pg['hollow'] if g in subset_groups}
    sub_rings = {(g, m) for (g, m) in pg['rings'] if g in subset_groups}
    style_ov = {k: {'label': v} for k, v in pg['label_overrides'].items()}

    present_models = [m for m in MODEL_ORDER if any((g, m) in sub_table for g in subset_groups)]
    ylabel = (
        r"Spearman's $\rho$ (mean over WTs)"
        if set(subset_groups).issubset({'x0', 'x1'})
        else r"Spearman's $\rho$ (mean over assays / domains)"
    )
    style.dot_panel(
        ax, subset_groups, present_models, sub_table, sub_cis,
        highlight=['ESM-MSR', 'ESM-MSR σ=0.5'], highlight_scale=1.05, hollow=sub_hollow,
        ylabel=ylabel, xlabels=sub_labels, rot=0, size=5.6, spread=0.82, ylim=ylim, style_overrides=style_ov,
    )
    offs_all = np.linspace(-0.41, 0.41, len(present_models))
    ov_labels = _overlap_short_labels()
    for (g, m) in sorted(sub_rings, key=lambda k: present_models.index(k[1])):
        x_pt = subset_groups.index(g) + offs_all[present_models.index(m)]
        y_pt = sub_table[(g, m)]
        ax.plot(x_pt, y_pt, marker='o', ms=11.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)
        lbl = ov_labels.get((g, m))
        if lbl:
            lo_ci, hi_ci = sub_cis.get((g, m), (y_pt, y_pt))
            y_txt, va_txt = (lo_ci if np.isfinite(lo_ci) else y_pt) - 0.036, 'top'
            ax.text(
                x_pt, y_txt, lbl, ha='center', va=va_txt,
                fontsize=6.8, fontweight='semibold', color=style.RING, zorder=8,
                bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.4),
            )
    hs = [
        Line2D([0], [0], label=pg['label_overrides'].get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.8))
        for m in present_models
    ]
    if sub_rings:
        hs.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label='training overlap (GeoDDG-3D, ESM3ΔG)'))
    if sub_hollow:
        hs += style.version_handles()
    ax.legend(
        handles=hs, loc=leg_loc, bbox_to_anchor=leg_anchor, ncol=ncol_leg, fontsize=leg_fs,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.65, handletextpad=0.25, borderpad=0.30, labelspacing=0.26,
    )


def _thermo_data(B: int = 1000) -> dict:
    thermo_csv = results_dir('thermostability', create=False) / 'thermostability_rho.csv'
    if not csv_meets_min_B(thermo_csv, B):
        from . import p01_benchmarks_external as p01

        print(f'[p05] Refreshing {thermo_csv.name} at B={B:,} (missing or B < {B:,})')
        S = p01.refresh_thermostability_rho(B=B)
    else:
        S = pd.read_csv(thermo_csv)
    S = S[~S['dataset'].isin(EXCLUDE_THERMO)].copy()
    sets_all = sorted(S['dataset'].unique())
    seed1 = S[S['model'] == 'ESM-MSR'].set_index('dataset')['rho']
    f_ab = results_dir('ablation', create=False) / 'cells_long.csv'
    mean_ab = {}
    if f_ab.exists():
        c = pd.read_csv(f_ab)
        c = c[(c['family'] == 'FINAL_p0') & (c['head'] == 'primary') & c['dataset'].isin(sets_all)]
        if c['seed'].nunique() >= 2:
            mean_ab = c.groupby('dataset')['rho'].mean().to_dict()
    val = {d: float(mean_ab.get(d, seed1[d])) for d in sets_all}
    sets = sorted(sets_all, key=lambda d: -val[d])
    if 'ESM-MSR σ=0.5' not in S['model'].values:
        extra_rows = []
        for ds in sets:
            fr = load_frame(ds)
            fr_s, keys_used = seed_frame(ds, fr, models=['ESM-MSR σ=0.5'])
            if 'ESM-MSR σ=0.5' not in fr_s.preds:
                continue
            pt, rp = bootstrap_rho({ds: fr_s}, ['ESM-MSR σ=0.5'], kind='mutation', B=B, seed=11, per_protein=False)
            rho_pt, per_seed, _n, _ng = pt[ds]['ESM-MSR σ=0.5']
            lo, hi = ci(rp[ds]['ESM-MSR σ=0.5'])
            extra_rows.append(dict(
                model='ESM-MSR σ=0.5',
                key=keys_used['ESM-MSR σ=0.5'],
                dataset=ds,
                rho=float(rho_pt),
                lo=float(lo),
                hi=float(hi),
                leak_flag=False,
                seed_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan,
            ))
        if extra_rows:
            S = pd.concat([S, pd.DataFrame(extra_rows)], ignore_index=True)
    models = [m for m in MODEL_ORDER if (S['model'] == m).any()]
    S = S[S['model'].isin(models)].copy()
    S['version'] = [
        'singles' if M.BY_NAME[r.model].two_versions and r.key == M.BY_NAME[r.model].single
        else ('doubles' if M.BY_NAME[r.model].two_versions else '')
        for r in S.itertuples()
    ]
    ymin = min(0.10, float(np.floor((np.nanmin(S['lo']) - 0.03) * 20) / 20))
    return dict(S=S, sets=sets, val=val, models=models, ymin=ymin)


def _draw_thermo(ax, th: dict, ylim=None) -> list:
    S, sets, models = th['S'], th['sets'], th['models']
    table = {(r.dataset, r.model): r.rho for r in S.itertuples()}
    cis = {(r.dataset, r.model): (r.lo, r.hi) for r in S.itertuples()}
    hollow = {(r.dataset, r.model) for r in S.itertuples() if r.version == 'singles'}
    spread = 0.82
    label_ov = {
        'Rosetta': 'Rosetta',
        'ESM3-small-open': 'ESM3-small-open',
        'ESM-MSR': 'ESM-MSR σ = 1.0',
        'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5',
    }
    style.dot_panel(
        ax, sets, models, table, cis,
        highlight=['ESM-MSR', 'ESM-MSR σ=0.5'], highlight_scale=1.05, hollow=hollow,
        ylabel=r"Spearman's $\rho$ (pooled)",
        xlabels=[LABEL.get(d, d) for d in sets],
        rot=0, ylim=ylim or (th['ymin'], 0.98), spread=spread, size=5.2,
    )
    offs = np.linspace(-spread / 2, spread / 2, len(models))
    ov_labels = _overlap_short_labels()
    for i, d in enumerate(sets):
        sub_d = S[S['dataset'] == d].set_index('model')
        for j, m in enumerate(models):
            if m not in sub_d.index:
                continue
            r0 = sub_d.loc[m]
            if isinstance(r0, pd.DataFrame):
                r0 = r0.iloc[0]
            if r0['leak_flag']:
                x_pt = i + offs[j]
                y_pt = float(r0['rho'])
                ax.plot(x_pt, y_pt, marker='o', ms=10.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)
                lbl = ov_labels.get((d, m))
                if lbl:
                    lo_ci, hi_ci = float(r0['lo']), float(r0['hi'])
                    # Always place GeoDDG-3D above and ESM3ΔG below, clearing immediate neighbor whiskers
                    place_above = (m == 'GeoDDG-3D')
                    nbr_js = [k for k in (j - 1, j + 1) if 0 <= k < len(models) and models[k] in sub_d.index]
                    if place_above:
                        ref_hi = max(hi_ci, y_pt + (0.018 if y_pt >= 0.88 else 0.025))
                        if d == 's461':
                            for k in nbr_js:
                                rk = sub_d.loc[models[k]]
                                if isinstance(rk, pd.DataFrame):
                                    rk = rk.iloc[0]
                                ref_hi = max(ref_hi, float(rk['hi']))
                        pad_top = 0.012 if ref_hi >= 0.88 else 0.030
                        y_txt = ref_hi + pad_top
                        va_txt = 'bottom'
                        anchor_y = max(hi_ci, y_pt + 0.024)
                    else:
                        ref_lo = min(lo_ci, y_pt - 0.025)
                        for k in nbr_js:
                            rk = sub_d.loc[models[k]]
                            if isinstance(rk, pd.DataFrame):
                                rk = rk.iloc[0]
                            ref_lo = min(ref_lo, float(rk['lo']))
                        if d in ('ptmul', 'm1261') and 'SPURS' in sub_d.index:
                            rsp = sub_d.loc['SPURS']
                            if isinstance(rsp, pd.DataFrame):
                                rsp = rsp.iloc[0]
                            ref_lo = min(ref_lo, float(rsp['lo']))
                        y_txt = ref_lo - 0.036
                        va_txt = 'top'
                        anchor_y = min(lo_ci, y_pt - 0.024)
                    need_leader = abs(y_txt - anchor_y) > 0.052
                    if need_leader:
                        ax.annotate(
                            lbl, (x_pt, anchor_y), xytext=(x_pt, y_txt), textcoords='data',
                            ha='center', va=va_txt, fontsize=6.6, fontweight='semibold', color=style.RING,
                            arrowprops=dict(arrowstyle='-', color=style.RING, lw=0.55, alpha=0.55, shrinkA=1.5, shrinkB=2.0),
                            bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.35),
                            zorder=8,
                        )
                    else:
                        ax.text(
                            x_pt, y_txt, lbl, ha='center', va=va_txt,
                            fontsize=6.6, fontweight='semibold', color=style.RING, zorder=8,
                            bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.35),
                        )
    hs = [Line2D([0], [0], label=label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.8)) for m in models]
    flagged = [m for m in models if S[S['model'] == m]['leak_flag'].any()]
    hs.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label=f'training overlap ({", ".join(flagged)})'))
    return hs + style.version_handles()


def _load_esm3_catalog_pareto(B: int = 1000, refresh: bool = False) -> pd.DataFrame:
    """Compute (or load cached) Biophys-2 vs Func-3 scores on the 176 held-out ProteinGym assays
    for the ESM3 zero-shot catalog variants shown in Figure 3d:
      - ESM3-small-open (unmasked, pLDDT=0, cal.)        [176/176]
      - ESM3-small-open (indep., pLDDT=1, nocal)         [176/176]
      - ESM3-medium (indep.)                             [173/176]
      - ESM3-large (indep.)                              [173/176]
    """
    from scipy.stats import spearmanr
    from msr_analysis.paths import MSR_ROOT, resolve_family_dir
    from msr_analysis.proteingym import pgym_reference

    pareto_dir = results_dir('99_misc/pgym_pareto', create=True)
    cache_csv = pareto_dir / 'pgym_176_esm3_catalog_pareto.csv'
    if cache_csv.exists() and not refresh:
        df_c = pd.read_csv(cache_csv, index_col='model')
        if 'B' in df_c.columns and int(df_c['B'].iloc[0]) == int(B):
            return df_c

    ref = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref.index)
    units = ref['uniprot'].astype(str) + '|' + ref['category'].astype(str)
    cats = ref['category']
    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    multi_set = {p.stem for p in (cat_root / 'esm3-small-open-true-zs/unmasked/proteingym_multi').glob('*.csv')}

    specs = [
        (
            'ESM3-small (unmasked, pLDDT=0, cal.)',
            resolve_family_dir(MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt', 'FINAL_p0') / 's1',
            MSR_ROOT / 'pgym_results/unmasked-esm-msr-small/sigma0.0_no_plddt',
        ),
        (
            'ESM3-small (indep., pLDDT=1, nocal)',
            cat_root / 'esm3-small-open-true-zs/independent/proteingym_wt',
            cat_root / 'esm3-small-open-true-zs/independent/proteingym_full_multi',
        ),
        (
            'ESM3-medium (indep.)',
            cat_root / 'esm3-medium-2024-08/proteingym_wt',
            cat_root / 'esm3-medium-2024-08/proteingym_full_multi',
        ),
        (
            'ESM3-large (indep.)',
            cat_root / 'esm3-large-2024-03/proteingym_wt',
            cat_root / 'esm3-large-2024-03/proteingym_full_multi',
        ),
    ]

    def _safe_r(p: np.ndarray, y: np.ndarray) -> float:
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() < 3:
            return np.nan
        pv, yv = p[ok], y[ok]
        if np.ptp(pv) == 0 or np.ptp(yv) == 0:
            return np.nan
        return float(spearmanr(pv, yv)[0])

    rng = np.random.default_rng(17)
    rows = []
    for name, wt_dir, cb_dir in specs:
        vals = {}
        for dms in dms_ids:
            p_cb = cb_dir / f'{dms}.csv'
            p_wt = wt_dir / f'{dms}.csv'
            r_val = np.nan
            if dms in multi_set and p_cb.exists():
                hdr = set(pd.read_csv(p_cb, nrows=0).columns)
                if 'combined_pred' in hdr:
                    df = pd.read_csv(p_cb, usecols=['DMS_score', 'combined_pred'])
                    r_val = _safe_r(df['combined_pred'].to_numpy(float), df['DMS_score'].to_numpy(float))
            if not np.isfinite(r_val) and p_wt.exists():
                hdr = set(pd.read_csv(p_wt, nrows=0).columns)
                col = 'wt_lora_pred' if 'wt_lora_pred' in hdr else ('esm3_score' if 'esm3_score' in hdr else None)
                if col:
                    df = pd.read_csv(p_wt, usecols=['DMS_score', col])
                    r_val = _safe_r(df[col].to_numpy(float), df['DMS_score'].to_numpy(float))
            vals[dms] = r_val
        ser = pd.Series(vals, index=dms_ids)
        # Per-(UniProt, Selection Type) unit means within each category
        u_vals: dict[str, np.ndarray] = {}
        c_means: dict[str, float] = {}
        for c_nm in ('Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness'):
            m = (cats == c_nm) & ser.notna()
            uv = ser[m].groupby(units[m]).mean().to_numpy(float) if m.any() else np.array([], float)
            u_vals[c_nm] = uv
            c_means[c_nm] = float(uv.mean()) if len(uv) else np.nan
        bx = float(np.mean([c_means['Stability'], c_means['Expression']]))
        fy = float(np.mean([c_means['Activity'], c_means['Binding'], c_means['OrganismalFitness']]))
        # Category-stratified unit bootstrap CIs
        b_bx = np.empty(B, dtype=float)
        b_fy = np.empty(B, dtype=float)
        c_boots = {}
        for c_nm, uv in u_vals.items():
            idx = rng.integers(0, len(uv), size=(B, len(uv)))
            c_boots[c_nm] = uv[idx].mean(axis=1)
        b_bx = 0.5 * (c_boots['Stability'] + c_boots['Expression'])
        b_fy = (c_boots['Activity'] + c_boots['Binding'] + c_boots['OrganismalFitness']) / 3.0
        bx_lo, bx_hi = ci(b_bx)
        fy_lo, fy_hi = ci(b_fy)
        rows.append(dict(
            model=name,
            n_scored=int(ser.notna().sum()),
            Biophys2_macro=bx, Biophys2_lo=bx_lo, Biophys2_hi=bx_hi,
            Func3_macro=fy, Func3_lo=fy_lo, Func3_hi=fy_hi,
            PG_avg=float(np.mean(list(c_means.values()))),
            B=int(B),
        ))
    out_df = pd.DataFrame(rows).set_index('model')
    atomic_to_csv(out_df.reset_index(), cache_csv, index=False, float_format='%.5f')
    return out_df


def _draw_pareto_panel(ax, B: int = 1000) -> dict:
    """Draw Panel d: Biophys-2 vs Functional-3 ProteinGym Pareto frontier (176 unseen assays)."""
    pareto_dir = results_dir('99_misc/pgym_pareto', create=False)
    tab = pd.read_csv(pareto_dir / 'pgym_176_all105_summary.csv', index_col='model')
    cis_df = pd.read_csv(pareto_dir / 'pgym_176_bootstrap_cis.csv')
    ci_map = {(r.model, r.metric): (float(r.lo), float(r.hi)) for r in cis_df.itertuples()}
    esm3_cat = _load_esm3_catalog_pareto(B=B)

    xcol, ycol = 'Biophys2_macro', 'Func3_macro'
    ax.set_xlim(0.24, 0.775)
    ax.set_ylim(0.055, 0.542)

    import sys as _sys
    from pathlib import Path as _Path
    _scripts_dir = str(_Path(__file__).resolve().parents[1] / 'scripts')
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    from _pareto_view_companions import (
        draw_wt_combined_pair,
        load_wt_vs_combined_companions,
        wt_combined_legend_handles,
    )
    comp = load_wt_vs_combined_companions()

    # 1. Public zero-shot models (3 modality groups -> only these appear in the legend)
    pub_mod_style = {
        'Sequence-only': dict(color='#b8c0c8', marker='o', s=28, alpha=0.58, zorder=2, label='Public: Sequence-only (46)'),
        'Structure + Sequence (no MSA)': dict(color='#4d90bd', marker='s', s=34, alpha=0.75, zorder=3, label='Public: Structure + Seq., no MSA (26)'),
        'MSA / Retrieval': dict(color='#e08c3a', marker='^', s=36, alpha=0.75, zorder=3, label='Public: MSA / Retrieval (23)'),
    }
    legend_handles = []
    for mod, kw in pub_mod_style.items():
        sub = tab[tab['modality'] == mod]
        if len(sub):
            sub_plot = sub.drop(index=['ProSST-2048'], errors='ignore')
            ax.scatter(sub_plot[xcol], sub_plot[ycol], edgecolors='none', **kw)
            legend_handles.append(
                Line2D([0], [0], marker=kw['marker'], color='none', markerfacecolor=kw['color'],
                       markeredgecolor='none', markersize=6.2, alpha=min(1.0, kw['alpha'] + 0.15), label=kw['label'])
            )

    # 2. Compute exact 2D Pareto frontier across all 105 models (identical whether or not leaked baselines included)
    A = tab[[xcol, ycol]].to_numpy(float)
    names = tab.index.tolist()
    nd = [
        names[i]
        for i in range(len(names))
        if not any(np.all(A[j] >= A[i]) and np.any(A[j] > A[i]) for j in range(len(names)) if j != i)
    ]
    pf = tab.loc[nd].sort_values(xcol, ascending=False)
    px = pf[xcol].to_numpy(float)
    py = pf[ycol].to_numpy(float)
    sx, sy = [px[0]], [py[0]]
    for k in range(len(px) - 1):
        sx.extend([px[k + 1], px[k + 1]])
        sy.extend([py[k], py[k + 1]])
    ax.plot(sx, sy, color='#222222', lw=1.6, ls='-', alpha=0.80, zorder=5)
    legend_handles.append(
        Line2D([0], [0], color='#222222', lw=1.6, ls='-', label=f'Global Pareto frontier ({len(pf)} of {len(tab)})')
    )

    # Highlight notable public models (VenusREM on Pareto frontier, ProSST-2048 WT hollow + Dual-view solid, VespaG top seq-only)
    for nm, ec, s_sz in (
        ('VenusREM', '#111111', 64),
        ('VespaG', '#333333', 50),
    ):
        if nm in tab.index:
            m_st = pub_mod_style[tab.loc[nm, 'modality']]
            ax.scatter(
                tab.loc[nm, xcol], tab.loc[nm, ycol],
                s=s_sz, marker=m_st['marker'], facecolor=m_st['color'],
                edgecolor=ec, linewidth=1.1, zorder=7,
            )
    if 'ProSST-2048' in tab.index:
        ax.scatter(
            float(tab.loc['ProSST-2048', xcol]),
            float(tab.loc['ProSST-2048', ycol]),
            s=52, marker='s', facecolor='white',
            edgecolor='#1b4f72', linewidth=1.40, zorder=8,
        )

    # 3. All stability baselines with full ProteinGym data (canonical manuscript colors; marker shapes match panel d modality legend:
    #    o = Sequence-only, s = Structure + Seq. no MSA, ^ = MSA / Retrieval; labeled directly, omitted from legend)
    stab_models = [
        ('SPURS', 'SPURS', 's', False),
        ('MutateEverything', 'MutateEverything', '^', False),
        ('ThermoMPNN', 'ThermoMPNN', 's', False),
        ('GeoDDG-3D', 'GeoDDG-3D', 's', False),
        ('Rosetta', 'Rosetta', 's', False),
        ('ESM3ΔG', 'ESM3ΔG', 's', True),
        ('ESMtherm', 'ESMtherm', 'o', True),
    ]
    for tab_key, roster_name, mod_marker, has_overlap in stab_models:
        if tab_key not in tab.index:
            continue
        xv, yv = float(tab.loc[tab_key, xcol]), float(tab.loc[tab_key, ycol])
        m_obj = M.BY_NAME[roster_name]
        s_sz = 64 if mod_marker == '^' else (56 if mod_marker == 'o' else 54)
        ax.scatter(
            xv, yv, s=s_sz, marker=mod_marker, facecolor=m_obj.color,
            edgecolor='#ffffff', linewidth=0.55, zorder=8,
        )
        if has_overlap:
            ax.plot(xv, yv, marker='o', ms=12.0, mfc='none', mec=style.RING, mew=1.15, ls='none', zorder=9)

    legend_handles.append(
        Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.15, ls='none',
               label='Training overlap (ESM3ΔG, ESMtherm*)')
    )

    # 4. ESM-MSR trajectory in canonical manuscript greyscale (Structure + Seq., no MSA -> 's'):
    #    starts at canonical independent-masked ESM3-small-open (pLDDT=1, nocal) -> ESM-MSR σ = 0.5 -> ESM-MSR σ = 1.0
    #    (legacy unmasked ESM-MSR σ = 0 is omitted from figures)
    e3_indep_key = 'ESM3-small (indep., pLDDT=1, nocal)'
    e3_indep_row = esm3_cat.loc[e3_indep_key]
    xs = [float(e3_indep_row[xcol]), float(tab.loc['ESM-MSR (σ=0.5)', xcol]), float(tab.loc['ESM-MSR (σ=1.0)', xcol])]
    ys = [float(e3_indep_row[ycol]), float(tab.loc['ESM-MSR (σ=0.5)', ycol]), float(tab.loc['ESM-MSR (σ=1.0)', ycol])]
    ax.plot(xs, ys, color='#555555', lw=1.7, ls=':', alpha=0.90, zorder=6)

    msr_map = [
        ('ESM-MSR (σ=0.5)', 'ESM-MSR σ=0.5', 'ESM-MSR σ=0.5', 's', 58),
        ('ESM-MSR (σ=1.0)', 'ESM-MSR', 'ESM-MSR', 's', 62),
    ]
    for tab_key, roster_name, comp_key, mod_marker, s_sz in msr_map:
        xv, yv = float(tab.loc[tab_key, xcol]), float(tab.loc[tab_key, ycol])
        m_obj = M.BY_NAME[roster_name]
        if (tab_key, xcol) in ci_map and (tab_key, ycol) in ci_map:
            xlo, xhi = ci_map[(tab_key, xcol)]
            ylo, yhi = ci_map[(tab_key, ycol)]
            ax.errorbar(
                xv, yv,
                xerr=[[xv - xlo], [xhi - xv]],
                yerr=[[yv - ylo], [yhi - yv]],
                fmt='none', ecolor=m_obj.color, elinewidth=1.25, alpha=0.45, capsize=0, zorder=6,
            )
        draw_wt_combined_pair(
            ax,
            float(comp.loc[(comp_key, 'wt'), 'biophys2_seedmean']),
            float(comp.loc[(comp_key, 'wt'), 'func3_seedmean']),
            xv,
            yv,
            color=m_obj.color,
            s_solid=s_sz,
            s_hollow=s_sz - 6,
            marker=mod_marker,
            solid_edge='#ffffff',
            solid_lw=0.75,
            hollow_lw=1.35,
            z_link=8,
            z_hollow=9,
            z_solid=10,
        )

    # 4b. ESM3 zero-shot family (independent masking assumed by default, pLDDT=1, nocal):
    #     ESM3-small-open (176/176), ESM3-medium (173/176), ESM3-large (173/176); Structure + Seq., no MSA -> 's'
    esm3_indep_specs = [
        ('ESM3-small (indep., pLDDT=1, nocal)', '#5c6bc0', 54, 'ESM3-small-open', (0.552, 0.340), 'center', 'top', 'semibold'),
        ('ESM3-medium (indep.)', '#3949ab', 58, 'ESM3-medium\n(173/176)', (0.588, 0.506), 'center', 'bottom', 'semibold'),
        ('ESM3-large (indep.)', '#1a237e', 62, 'ESM3-large\n(173/176)', (0.362, 0.422), 'right', 'bottom', 'semibold'),
    ]
    for e_key, e_col, e_sz, e_lbl, (tx, ty), ha, va, e_fw in esm3_indep_specs:
        if e_key not in esm3_cat.index:
            continue
        er = esm3_cat.loc[e_key]
        ex, ey = float(er[xcol]), float(er[ycol])
        ax.scatter(
            ex, ey, s=e_sz, marker='s', facecolor=e_col,
            edgecolor='#ffffff', linewidth=0.7, zorder=10,
        )
        ax.annotate(
            e_lbl, (ex, ey), xytext=(tx, ty), textcoords='data',
            fontsize=7.2, fontweight=e_fw, color=e_col, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.65, shrinkA=1, shrinkB=4),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.4),
            zorder=11,
        )

    # 5. Explicit non-overlapping labels for ALL stability baselines, ESM-MSR greyscale trajectory, and top public methods
    label_specs = {
        # ESM-MSR greyscale trajectory
        'ESM-MSR (σ=1.0)': ('ESM-MSR σ = 1.0', (12, -16), 'bold', '#000000', True),
        'ESM-MSR (σ=0.5)': ('ESM-MSR σ = 0.5', (14, 14), 'bold', '#333333', True),
        # Top public methods by modality
        'VenusREM': ('VenusREM (MSA)', (26, 16), 'bold', '#8a4b00', True),
        'S3F_MSA': ('S3F_MSA', (-12, 16), 'normal', '#8a4b00', True),
        'ProSST-2048': ('ProSST-2048 (top no-MSA)', (20, 6), 'normal', '#1b4f72', True),
        'VespaG': ('VespaG\n(top seq-only)', (-44, 14), 'bold', '#444444', True),
        # All 7 stability baselines (explicitly labeled, omitted from legend)
        'SPURS': ('SPURS', (20, 14), 'semibold', M.BY_NAME['SPURS'].color, True),
        'MutateEverything': ('Mutate Everything', (22, -6), 'semibold', M.BY_NAME['MutateEverything'].color, True),
        'ThermoMPNN': ('ThermoMPNN', (16, -20), 'semibold', M.BY_NAME['ThermoMPNN'].color, True),
        'GeoDDG-3D': ('GeoDDG-3D', (15, -6), 'semibold', M.BY_NAME['GeoDDG-3D'].color, True),
        'Rosetta': ('Rosetta', (-14, -22), 'semibold', M.BY_NAME['Rosetta'].color, True),
        'ESM3ΔG': ('ESM3ΔG', (13, -3), 'semibold', M.BY_NAME['ESM3ΔG'].color, True),
        'ESMtherm': ('ESMtherm*', (13, 0), 'semibold', M.BY_NAME['ESMtherm'].color, True),
    }
    for nm, (txt, (dx, dy), fw, col_t, use_arrow) in label_specs.items():
        if nm not in tab.index:
            continue
        xv, yv = float(tab.loc[nm, xcol]), float(tab.loc[nm, ycol])
        ha = 'left' if dx >= 0 else 'right'
        va = 'bottom' if dy > 2 else ('top' if dy < -2 else 'center')
        ax.annotate(
            txt, (xv, yv), xytext=(dx, dy), textcoords='offset points',
            fontsize=7.8, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.65, shrinkA=1, shrinkB=4) if use_arrow else None,
            bbox=dict(fc='white', ec='none', alpha=0.80, pad=0.45),
            zorder=11,
        )

    legend_handles.extend(wt_combined_legend_handles(markersize=5.6))

    ax.set_xlabel("Biophysical properties: mean Spearman's ρ\n(Stability [n = 37] & Expression [n = 18])", fontsize=9.8)
    ax.set_ylabel("Functional properties: mean Spearman's ρ\n(Activity [38], Binding [13], Org. fitness [70])", fontsize=9.8)
    ax.grid(color=style.GRID, lw=0.6, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(
        handles=legend_handles, loc='lower right', fontsize=7.2,
        frameon=True, facecolor='white', edgecolor='#cccccc',
        borderpad=0.42, labelspacing=0.28, handletextpad=0.42,
    )
    partial_notes = []
    for e_key, e_short in (('ESM3-medium (indep.)', 'ESM3-med'), ('ESM3-large (indep.)', 'ESM3-lg')):
        if e_key in esm3_cat.index:
            ns_e = int(esm3_cat.loc[e_key, 'n_scored'])
            if ns_e < 176:
                partial_notes.append(f'{e_short} {ns_e}/176')
    return dict(n_models=len(tab), pareto_models=list(pf.index), partial_detail=', '.join(partial_notes))


def _add_partial_watermark(ax, detail: str = '', *, xy=(0.50, 0.50), fontsize: float = 13.5) -> None:
    """Place a light, non-intrusive diagonal watermark on any sub-figure with partial/missing data."""
    txt = f'PARTIAL DATA\n{detail}' if detail else 'PARTIAL DATA'
    ax.text(
        xy[0], xy[1], txt,
        transform=ax.transAxes,
        ha='center', va='center',
        rotation=22,
        fontsize=fontsize, fontweight='bold',
        color='#7a1c1c', alpha=0.14,
        linespacing=1.18,
        zorder=25,
        clip_on=True,
    )


def run_summary_and_figure3(B: int) -> pd.DataFrame:
    out_sum = out_dir('summary')
    out_main = out_dir('main_text_figs')

    t_held, per_seed_held = load_sigma_pgym(heldout=True, drop_large=False, include_fallback_small=True)
    b_sig = B
    Rp_shared = sigma_delta_pvalues(t_held, per_seed_dep=per_seed_held, B=b_sig, seed=3)
    t_all_shared, _ = load_sigma_pgym(heldout=False, drop_large=False, include_fallback_small=True)
    sig_cache = (t_all_shared, Rp_shared)

    # pg_categories (pooled and per_scaffold); Figure 3b uses per-protein / per-WT averages across all 4 benchmarks (no Tobit link needed)
    pg_main = None
    for pooled in (True, False):
        pg = _pg_prepare(B=B, pooled=pooled, sigma_cache=sig_cache)
        if not pooled:
            pg_main = pg
        fig = plt.figure(figsize=(15.6, 6.3))
        gs = fig.add_gridspec(1, 2, width_ratios=[0.43, 0.57], wspace=0.15)
        ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        _draw_pg_left(ax, pg)
        draw_property_sigma_panel(ax2, pg['t_all'], pg['Rp'], mark_leaks=True, stats_without_leaks=True, compact=True)
        kwt = dict(fontsize=7.4, color='#444444')
        tt = fig.text(0.012, 0.008, style.wrap_to_px(fig, pg['note'], 0.975 * fig.bbox.width, **kwt), va='bottom', ha='left', **kwt)
        foot = tt.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height
        fig.subplots_adjust(left=0.05, right=0.995, top=0.89, bottom=foot + 0.115)
        for a_ax, letter in ((ax, 'b'), (ax2, 'c')):
            pos = a_ax.get_position()
            fig.text(pos.x0 - (0.047 if letter == 'b' else 0.052), 0.985, letter, ha='left', va='top', fontsize=14, fontweight='bold')
        style.save(fig, out_sum / ('pg_categories' if pooled else 'pg_categories_per_scaffold'))

    # thermostability_sets + CSV
    th = _thermo_data(B=B)
    fig_t, ax_t = plt.subplots(figsize=(11.2, 5.8))
    hs_t = _draw_thermo(ax_t, th)
    fig_t.legend(handles=hs_t, loc='upper center', bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=8.0, frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=1.1, handletextpad=0.3)
    fig_t.suptitle("External thermostability sets: Spearman's ρ across models (seeds 1-3 averaged; whiskers: 95% mutation-level bootstrap)", x=0.012, ha='left', y=0.985, fontsize=10.5, fontweight='bold')
    kw = dict(fontsize=8.0, color='#444444')
    t_txt = fig_t.text(0.012, 0.01, style.wrap_to_px(fig_t, THERMO_NOTE, 0.96 * fig_t.bbox.width, **kw), va='bottom', ha='left', **kw)
    foot_t = t_txt.get_window_extent(fig_t.canvas.get_renderer()).height / fig_t.bbox.height
    fig_t.tight_layout(rect=(0.0, foot_t + 0.02, 1.0, 0.86))
    style.save(fig_t, out_sum / 'thermostability_sets')

    order_map = {d: i + 1 for i, d in enumerate(th['sets'])}
    D_th = th['S'].assign(order=th['S']['dataset'].map(order_map), msr_p0_seed_mean=th['S']['dataset'].map(th['val'])).sort_values(['order', 'model'])
    atomic_to_csv(D_th, out_sum / 'thermostability_sets.csv', index=False, float_format='%.4f')

    # Main-text Figure 3 (portrait 3-row layout:
    #   Row 1 (full width): a (External thermostability, 8 datasets)
    #   Row 2 (side-by-side): b (All 4 held-out benchmarks) | c (ProteinGym 5-category LoRA-scale sigma sweep)
    #   Row 3 (full width): d (External Thermostability vs Non-Stability ProteinGym continuous 2-way Pareto)
    #   No in-figure footnote.)
    assert pg_main is not None
    fig3 = plt.figure(figsize=(16.8, 19.4), facecolor='white')
    axa = fig3.add_axes([0.066, 0.765, 0.920, 0.214])
    axb = fig3.add_axes([0.064, 0.472, 0.476, 0.224])
    axc = fig3.add_axes([0.628, 0.472, 0.358, 0.224])
    axd = fig3.add_axes([0.078, 0.047, 0.908, 0.353])

    hs3 = _draw_thermo(axa, th, ylim=(th['ymin'], 1.27))
    axa.set_yticks([t for t in np.arange(np.ceil(th['ymin'] * 5) / 5, 1.0001, 0.2)])
    axa.legend(
        handles=hs3, loc='upper center', bbox_to_anchor=(0.5, 0.994), ncol=6, fontsize=13.0,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.75, handletextpad=0.25, borderpad=0.30, labelspacing=0.24,
    )

    def _fmt_piut_3(p: float) -> str:
        if p <= 1.5e-4:
            return '<10^{-4}'
        if p < 0.01:
            return f'={p:.4f}'
        return f'={p:.3f}'

    # Compact 8-dataset Holm-Bonferroni-adjusted p_IUT (< 0.05) callouts on Panel a datasets
    p3a_csv = results_dir('main_text_figs', create=False) / 'pvalues' / 'figure3a_thermostability_pvalues.csv'
    if p3a_csv.exists():
        df3a_p = pd.read_csv(p3a_csv)
        iut3a_sub = df3a_p[df3a_p['test_type'] == 'iut_beats_all_clean'].set_index('benchmark')
        iut3a_raw = iut3a_sub['p_one_sided_uncorrected']
        disp_lbls = [LABEL.get(ds, ds) for ds in th['sets']]
        raw_vec = np.array([float(iut3a_raw.get(lbl_ds, np.nan)) for lbl_ds in disp_lbls], dtype=float)
        holm_vec = holm(raw_vec)
        for i_ds, ds in enumerate(th['sets']):
            p_h = float(holm_vec[i_ds])
            if np.isfinite(p_h) and p_h < 0.05:
                y_pos = 0.955 if ds in ('ptmul', 'm1261') else (th['ymin'] + 0.032)
                va_pos = 'top' if ds in ('ptmul', 'm1261') else 'bottom'
                axa.text(
                    i_ds, y_pos, rf'$p_{{\mathrm{{IUT,Holm}}}}{_fmt_piut_3(p_h)}$',
                    ha='center', va=va_pos, fontsize=12.4, fontweight='semibold', color='#111111',
                    bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#cccccc', alpha=0.90),
                    zorder=9,
                )

    _draw_pg_left(
        axb, pg_main, ylim=(0.04, 1.32),
        leg_loc='upper center', leg_anchor=(0.50, 0.996), ncol_leg=3, leg_fs=12.2,
    )
    axb.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    # Compact p_IUT (< 0.05) callouts on Panel b benchmarks where ESM-MSR beats all clean comparators simultaneously
    p3b_csv = results_dir('main_text_figs', create=False) / 'pvalues' / 'figure3b_heldout_benchmarks_pvalues.csv'
    if p3b_csv.exists():
        df3b_p = pd.read_csv(p3b_csv)
        iut3b = df3b_p[df3b_p['test_type'] == 'iut_beats_all_clean'].set_index('benchmark')['p_one_sided_uncorrected']
        b_key_map = {
            'MegaScale': 'MegaScale_capped_test',
            'PG avg': 'ProteinGym_heldout_176_assays',
            'Domainome': 'Domainome_heldout_436_domains',
            'x0': 'MGnify_heldout_per_wt',
            'x1': 'Rocklin_designs_heldout_per_wt',
        }
        for i_g, gk in enumerate(pg_main['groups']):
            b_nm = b_key_map.get(gk)
            p_v = float(iut3b.get(b_nm, np.nan)) if b_nm else np.nan
            if np.isfinite(p_v) and p_v < 0.05:
                y_pos_b = 0.55 if gk == 'x1' else 0.068
                axb.text(
                    i_g, y_pos_b, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut_3(p_v)}$',
                    ha='center', va='bottom', fontsize=12.4, fontweight='semibold', color='#111111',
                    bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#cccccc', alpha=0.90),
                    zorder=9,
                )
    # Wrap Panel b x-tick parentheticals cleanly onto 3 lines so labels reach ~5.8 pt printed without touching
    _b_wrapped = [
        lbl.get_text().replace('held-out ', 'held-out\n')
        for lbl in axb.get_xticklabels()
    ]
    axb.set_xticklabels(_b_wrapped, linespacing=0.95)
    # Audit check: MutateEverything on MGnify uses Stage 2 (Stage 1 singles predictions still missing)
    _mg_tbl = results_dir('mgnify', create=False) / 'mgnify_models_per_scaffold.csv'
    _me_mg_partial = True
    _me_mg_note = 'ME MGnify St2 partial'
    if _mg_tbl.exists():
        _mdf = pd.read_csv(_mg_tbl)
        _me_r = _mdf[(_mdf['dataset'] == 'MGnify') & (_mdf['model'] == 'MutateEverything')]
        if not _me_r.empty:
            _cov = float(_me_r['coverage'].iloc[0])
            _ro = str(_me_r['readout'].iloc[0])
            _me_mg_partial = (_cov < 0.999) or ('partial' in _ro.lower()) or ('stage 2' in _ro.lower() and 'stage 1' not in _ro.lower())
            if _cov >= 0.999 and 'stage 2' in _ro.lower():
                _me_mg_note = 'ME MGnify St2\n(100% WTs; no St1)'
            else:
                _me_mg_note = f'ME MGnify St2\n({_cov * 100:.1f}% WTs)'
    if _me_mg_partial:
        _mg_x_frac = (pg_main['groups'].index('x0') + 0.5) / len(pg_main['groups']) if 'x0' in pg_main['groups'] else 0.14
        _add_partial_watermark(axb, _me_mg_note, xy=(_mg_x_frac, 0.24), fontsize=10.8)

    draw_property_sigma_panel(
        axc, pg_main['t_all'], pg_main['Rp'],
        mark_leaks=True, stats_without_leaks=True, compact=False,
        p_stars=True, two_line_headers=True, short_sigma_ticks=True,
        show_medians=False, bracket_uniform_stars=True,
        include_zero=False,
    )
    import sys as _sys
    from pathlib import Path as _Path
    _scripts_dir = str(_Path(__file__).resolve().parents[1] / 'scripts')
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    from pareto_thermo_vs_nonstab_pgym import draw_fig3d_thermo_vs_nonstab_pairwise
    draw_fig3d_thermo_vs_nonstab_pairwise(axd, B=B, layout='wide')

    # Apply Nature-standard printed typography hierarchy on the 16.8 x 17.6 in canvas (scale ~0.422x at 180 mm):
    #   - Panel letters (a-d): 19.2 pt canvas (~8.06 pt bold printed; Nature exact 8 pt spec)
    #   - Axis titles: 15.6-16.2 pt canvas (~6.5-6.8 pt printed; Nature 6-7 pt ideal)
    #   - Ticks, category headers, Pareto callouts, legends: 13.0-14.5 pt canvas (~5.5-6.1 pt printed)
    #   - Dense 25-column Panel c x-tick stars: 12.2 pt canvas (~5.12 pt printed; safely above 5.0 pt floor without overlap)
    axa.yaxis.label.set_fontsize(16.2)
    axa.tick_params(axis='both', labelsize=14.4)
    for t in axa.texts:
        t.set_fontsize(13.0)

    axb.yaxis.label.set_fontsize(15.6)
    axb.tick_params(axis='y', labelsize=14.4)
    axb.tick_params(axis='x', labelsize=12.6)
    for lbl in axb.get_xticklabels():
        lbl.set_fontsize(12.6)
    for t in axb.texts:
        if 'PARTIAL DATA' not in t.get_text():
            t.set_fontsize(12.2)

    axc.yaxis.label.set_fontsize(15.6)
    axc.xaxis.label.set_fontsize(12.1)
    axc.xaxis.labelpad = 12
    axc.tick_params(axis='y', labelsize=14.4)
    axc.tick_params(axis='x', labelsize=12.2)
    for lbl in axc.get_xticklabels():
        lbl.set_fontsize(12.2)
    for t in axc.texts:
        if t.get_text().strip() in ('***', '****'):
            t.set_fontsize(12.2)
        else:
            t.set_fontsize(14.0)

    axd.xaxis.label.set_fontsize(16.2)
    axd.yaxis.label.set_fontsize(15.8)
    axd.tick_params(axis='both', labelsize=14.4)
    for t in axd.texts:
        txt_s = t.get_text()
        if '↔' in txt_s:
            t.set_fontsize(14.5)
        elif 'p_{\\mathrm{IUT}}' in txt_s or 'vs. transfer' in txt_s:
            t.set_fontsize(12.6)
        else:
            t.set_fontsize(12.2)
    if axd.get_legend() is not None:
        for t in axd.get_legend().get_texts():
            t.set_fontsize(12.1)

    fig3.canvas.draw()
    for ax_x, lt, dx, dy in (
        (axa, 'a', -0.058, 0.017),
        (axb, 'b', -0.058, 0.041),
        (axc, 'c', -0.058, 0.041),
        (axd, 'd', -0.070, 0.022),
    ):
        pos = ax_x.get_position()
        fig3.text(pos.x0 + dx, pos.y1 + dy, lt, ha='left', va='top', fontsize=19.2, fontweight='bold')

    style.save(fig3, out_main / 'figure3')

    # Keep the standalone README Pareto frontier figure (and summary block) synced with Main Fig. 3d
    from pareto_thermo_vs_nonstab_pgym import render_readme_pareto_fig3d
    render_readme_pareto_fig3d(B=B, update_readme=(B >= 1000))

    # Preserve the 105-model ProteinGym Biophysical-vs-Functional Pareto plot in SI
    out_si = out_dir('supplementary_figs')
    fig_pg_si, ax_pg_si = plt.subplots(figsize=(9.6, 6.3), facecolor='white')
    _draw_pareto_panel(ax_pg_si, B=B)
    fig_pg_si.tight_layout()
    style.save(fig_pg_si, out_si / '_pgym_pareto_biophys_vs_func')
    return D_th


# ----------------------------------------------------------------------------------------------
# 2. Thermostability paired p-values & PTMUL/PTMUL-D Dual-view vs WT-head test (01b)
# ----------------------------------------------------------------------------------------------
_PVAL_FR: dict = {}
_HEAD_FR: dict = {}
CHUNK = 5000


def _pval_worker(job):
    ds, kind, B_chunk, seed = job
    fr = _PVAL_FR[ds]
    pt, rp = bootstrap_rho({ds: fr}, list(fr.preds), kind=kind, B=B_chunk, seed=seed, per_protein=False)
    return ds, kind, dict(rp[ds]), {m: (v[0], v[2]) for m, v in pt[ds].items()}


def _head_worker(job):
    ds, kind, B_chunk, seed = job
    fr = _HEAD_FR[ds]
    pt, rp = bootstrap_rho({ds: fr}, list(fr.preds), kind=kind, B=B_chunk, seed=seed, per_protein=False)
    return ds, kind, dict(rp[ds]), {m: v[0] for m, v in pt[ds].items()}


def run_thermostability_pvalues(D_th: pd.DataFrame, B: int, workers: int = 4) -> None:
    out = out_dir('summary')
    sets = list(D_th.sort_values('order').drop_duplicates('dataset')['dataset'])
    leak = {(r.dataset, r.model): bool(r.leak_flag) for r in D_th.itertuples()}

    _PVAL_FR.clear()
    for ds, fr in fresh_frames(D_th[D_th['dataset'].isin(sets)]).items():
        _PVAL_FR[ds] = seed_frame(ds, fr)[0]

    jobs = [
        (ds, kind, min(CHUNK, B - i * CHUNK), 1000 * (1 + int(kind == 'protein')) + i)
        for ds in sets for kind in ('mutation', 'protein') for i in range(int(np.ceil(B / CHUNK)))
    ]
    with mp.get_context('fork').Pool(workers) as pool:
        res = pool.map(_pval_worker, jobs, chunksize=1)
    reps_acc: dict = {}
    pts: dict = {}
    for ds, kind, rp, pt in res:
        for m, v in rp.items():
            reps_acc.setdefault((ds, kind, m), []).append(v)
        pts[ds] = pt
    reps = {k: np.concatenate(v) for k, v in reps_acc.items()}

    rows, best = [], []
    for ds in sets:
        others = [m for m in EXT_ORDER if m != 'ESM-MSR' and m in pts[ds]]
        clean = [m for m in others if not leak.get((ds, m), False)]
        msr = pts[ds]['ESM-MSR'][0]
        for kind in ('mutation', 'protein'):
            e = reps[(ds, kind, 'ESM-MSR')]
            ps = {}
            for m in others:
                d = e - reps[(ds, kind, m)]
                lo, hi = np.nanquantile(d, [0.025, 0.975])
                ps[m] = boot_pvalue(d, null=0.0, alternative='two-sided')
                rows.append(dict(
                    dataset=ds, unit=kind, model=m,
                    excluded_training_overlap=leak.get((ds, m), False),
                    rho_msr=msr, rho_model=pts[ds][m][0], n_model=pts[ds][m][1],
                    delta=msr - pts[ds][m][0], lo=float(lo), hi=float(hi), p=ps[m], B=len(d),
                ))
            adj = dict(zip(clean, bonferroni([ps[m] for m in clean])))
            for r in rows:
                if r['dataset'] == ds and r['unit'] == kind:
                    r['p_bonf'] = adj.get(r['model'], np.nan)
            mx = np.max(np.vstack([reps[(ds, kind, m)] for m in clean]), axis=0)
            d_best = e - mx
            top = max(clean, key=lambda m: pts[ds][m][0])
            lo_b, hi_b = np.nanquantile(d_best, [0.025, 0.975])
            best.append(dict(
                dataset=ds, unit=kind, rho_msr=msr, best_model=top, rho_best=pts[ds][top][0],
                delta_point=msr - pts[ds][top][0], delta_vs_max_mean=float(np.nanmean(d_best)),
                lo=float(lo_b), hi=float(hi_b),
                p_vs_best=boot_pvalue(d_best, null=0.0, alternative='two-sided'),
                p_vs_runner_up=ps[top], msr_is_top=bool(msr > pts[ds][top][0]), B=len(d_best),
            ))

    P_df, Bt_df = pd.DataFrame(rows), pd.DataFrame(best)
    Bt_df['p_vs_best_bonf_sets'] = np.nan
    for kind in ('mutation', 'protein'):
        m_k = Bt_df['unit'] == kind
        Bt_df.loc[m_k, 'p_vs_best_bonf_sets'] = bonferroni(Bt_df.loc[m_k, 'p_vs_best'].to_numpy())
    atomic_to_csv(P_df, out / 'thermostability_sets_pvalues.csv', index=False, float_format='%.6g')
    atomic_to_csv(Bt_df, out / 'thermostability_sets_best.csv', index=False, float_format='%.6g')

    lines = [
        f'**ESM-MSR against the best other model without training overlap** (paired bootstrap, seeds 1-3 averaged, B = {B:,})',
        '',
        '| set | ESM-MSR ρ | best other (ρ) | Δρ | p, mutation resampling | p, protein resampling | p vs best, Bonferroni over sets (mutation / protein) |',
        '|---|---|---|---|---|---|---|',
    ]
    for ds in sets:
        m_r = Bt_df[(Bt_df['dataset'] == ds) & (Bt_df['unit'] == 'mutation')].iloc[0]
        p_r = Bt_df[(Bt_df['dataset'] == ds) & (Bt_df['unit'] == 'protein')].iloc[0]
        lines.append(
            f'| {LABEL.get(ds, ds)} | {m_r.rho_msr:.3f} | {m_r.best_model} ({m_r.rho_best:.3f}) | {m_r.delta_point:+.3f} | '
            f'{fmt_p(m_r.p_vs_best, B=B, prefix="")} | {fmt_p(p_r.p_vs_best, B=B, prefix="")} | '
            f'{fmt_p(m_r.p_vs_best_bonf_sets, B=B, prefix="")} / {fmt_p(p_r.p_vs_best_bonf_sets, B=B, prefix="")} |'
        )
    lines += [
        '',
        '**Pairwise: ESM-MSR against every model** (Δρ = ESM-MSR − model; p two-sided; Bonferroni over models without overlap of the set)',
        '',
        '| set | model | ρ model | Δρ | 95% interval (mutation) | p (mutation) | Bonferroni | p (protein) | Bonferroni |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for ds in sets:
        for m in [m for m in EXT_ORDER if m != 'ESM-MSR']:
            a_ = P_df[(P_df['dataset'] == ds) & (P_df['model'] == m) & (P_df['unit'] == 'mutation')]
            b_ = P_df[(P_df['dataset'] == ds) & (P_df['model'] == m) & (P_df['unit'] == 'protein')]
            if not len(a_):
                continue
            a_row, b_row = a_.iloc[0], b_.iloc[0]
            lines.append(
                f'| {LABEL.get(ds, ds)} | {m}{" *" if a_row.excluded_training_overlap else ""} | {a_row.rho_model:.3f} | '
                f'{a_row.delta:+.3f} | [{a_row.lo:+.3f}, {a_row.hi:+.3f}] | {fmt_p(a_row.p, B=B, prefix="")} | '
                f'{"–" if a_row.excluded_training_overlap else fmt_p(a_row.p_bonf, B=B, prefix="")} | {fmt_p(b_row.p, B=B, prefix="")} | '
                f'{"–" if a_row.excluded_training_overlap else fmt_p(b_row.p_bonf, B=B, prefix="")} |'
            )
    atomic_write_text(out / 'thermostability_sets_pvalues.md', '\n'.join(lines) + '\n')

    # PTMUL / PTMUL-D / M1261 Dual-view vs WT head paired test
    S_all = pd.read_csv(results_dir('thermostability', create=False) / 'thermostability_rho.csv')
    _HEAD_FR.clear()
    for ds in ('ptmul', 'ptmuld', 'm1261'):
        fr = fresh_frames(S_all[S_all['dataset'] == ds])[ds]
        _HEAD_FR[ds] = Frame(ds, fr.spine, {'comb': fr.preds['msrp0:comb'], 'wt': fr.preds['msrp0:wt']})
    h_jobs = [
        (ds, kind, min(CHUNK, B - i * CHUNK), 7300 + i)
        for ds in ('ptmul', 'ptmuld', 'm1261') for kind in ('mutation', 'protein') for i in range(int(np.ceil(B / CHUNK)))
    ]
    with mp.get_context('fork').Pool(workers) as pool:
        h_res = pool.map(_head_worker, h_jobs, chunksize=1)
    h_reps: dict = {}
    h_pts: dict = {}
    for ds, kind, rp, pt in h_res:
        for m, v in rp.items():
            h_reps.setdefault((ds, kind, m), []).append(v)
        h_pts[ds] = pt
    h_rows = []
    for ds in ('ptmul', 'ptmuld', 'm1261'):
        for kind in ('mutation', 'protein'):
            d = np.concatenate(h_reps[(ds, kind, 'comb')]) - np.concatenate(h_reps[(ds, kind, 'wt')])
            d = d[np.isfinite(d)]
            lo, hi = np.quantile(d, [0.025, 0.975])
            pt = h_pts[ds]
            h_rows.append(dict(
                dataset=ds, seeds='seeds 1-3 (mean)', unit=kind,
                rho_combined=pt['comb'], rho_wt=pt['wt'], delta=pt['comb'] - pt['wt'],
                lo=float(lo), hi=float(hi),
                p_one_sided=boot_pvalue(d, null=0.0, alternative='greater'),
                p_two_sided=boot_pvalue(d, null=0.0, alternative='two-sided'),
                B=len(d),
            ))
    atomic_to_csv(pd.DataFrame(h_rows), out / 'thermostability_sets_msr_heads.csv', index=False, float_format='%.6g')


# ----------------------------------------------------------------------------------------------
# 3. ESM-MSR vs ESM3ΔG cross-benchmark table & figure (22_esm_msr_vs_esm3dg.py, bug-fixed)
# ----------------------------------------------------------------------------------------------
def run_esm_msr_vs_esm3dg(B: int) -> pd.DataFrame:
    out = out_dir('esm_msr_vs_esm3dg')
    thermo_sets = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 's571', 'ptmul', 'ptmuld', 'm1261']
    leak_df = pd.read_csv(REFERENCE / 'leak_audit_matrix.csv')
    leak = dict(zip(leak_df.loc[leak_df['model'] == 'ESM3dG', 'dataset'], leak_df.loc[leak_df['model'] == 'ESM3dG', 'code'].fillna('')))

    def _paired_fr(ds_n: str, fr: Frame):
        msr_key = model_key_for_dataset('ESM-MSR', fr)
        if msr_key is None or 'esm3dg' not in fr.preds:
            return None
        a, b = fr.preds[msr_key], fr.preds['esm3dg']
        ok = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
        sp = fr.spine.copy()
        sp['use'] = sp['use'].to_numpy() & ok
        return Frame(ds_n, sp, {'ESM-MSR': a, 'ESM3dG': b})

    def _run_group(items: dict, kind: str, per_protein: bool, seed: int) -> list[dict]:
        frames = {k: v[0] for k, v in items.items()}
        pt, reps = bootstrap_rho(frames, ['ESM-MSR', 'ESM3dG'], kind=kind, B=B, seed=seed, per_protein=per_protein)
        g_rows = []
        for k, (_fr, metric, group, lk) in items.items():
            (rm, _ps, n, ng), (re, _ps2, _, _) = pt[k]['ESM-MSR'], pt[k]['ESM3dG']
            d = reps[k]['ESM-MSR'] - reps[k]['ESM3dG']
            g_rows.append(dict(
                group=group, benchmark=k, metric=metric, n=int(ng) if per_protein else int(n),
                msr=rm, msr_lo=ci(reps[k]['ESM-MSR'])[0], msr_hi=ci(reps[k]['ESM-MSR'])[1],
                esm3dg=re, e_lo=ci(reps[k]['ESM3dG'])[0], e_hi=ci(reps[k]['ESM3dG'])[1],
                delta=rm - re, d_lo=float(np.nanquantile(d, 0.025)), d_hi=float(np.nanquantile(d, 0.975)),
                p=boot_pvalue(d, null=0.0, alternative='two-sided'), paired=True, leak=lk,
            ))
        return g_rows

    rows = []
    th_items = {LABEL.get(ds, ds): (pfr, 'pooled rho', 'Thermostability sets', leak.get(ds, '')) for ds in thermo_sets for pfr in [_paired_fr(ds, load_frame(ds))] if pfr is not None}
    rows += _run_group(th_items, 'mutation', False, 11)
    avail_dms3 = [ds for ds in DMS3 if (TASKS / f'{ds}.csv.gz').exists()]
    dms_items = {LABEL.get(ds, ds): (pfr, 'pooled rho', 'DMS sets', leak.get(ds, '')) for ds in avail_dms3 for pfr in [_paired_fr(ds, load_frame(ds))] if pfr is not None}
    if dms_items:
        rows += _run_group(dms_items, 'mutation', False, 12)
    dom_pfr = _paired_fr('domainome', load_frame('domainome'))
    if dom_pfr is not None:
        rows += _run_group({'Domainome (held-out domains)': (dom_pfr, 'mean per-domain rho', 'Domainome', leak.get('domainome', ''))}, 'protein', True, 13)

    # ProteinGym held-out assays: joint [assay × seed] paired bootstrap via load_all_models_pgym (fixes T['pg:esm3dg'] KeyError!)
    mean_pg, seeds_pg = load_all_models_pgym(heldout=True)
    ok_pg = np.isfinite(mean_pg['ESM-MSR'].to_numpy()) & np.isfinite(mean_pg['ESM3ΔG'].to_numpy())
    mean_pg = mean_pg.loc[ok_pg]
    sub_seeds = {m: seeds_pg[m].loc[mean_pg.index] for m in ('ESM-MSR', 'ESM3ΔG')}
    sum_pg, reps_pg = boot_pgym_categories(sub_seeds, mean_pg['category'], B=B, seed=22)
    pt_lk = {(r.model, r.column): r for r in sum_pg.itertuples()}
    for c in ['PG avg', *PG_CATEGORIES]:
        rm_r, re_r = pt_lk[('ESM-MSR', c)], pt_lk[('ESM3ΔG', c)]
        d_pg = reps_pg['ESM-MSR'][c] - reps_pg['ESM3ΔG'][c]
        bench_lbl = 'PG average' if c == 'PG avg' else c
        rows.append(dict(
            group='ProteinGym (held-out assays)', benchmark=bench_lbl, metric='mean per-assay rho',
            n=int(rm_r.n_dms),
            msr=rm_r.value, msr_lo=rm_r.lo, msr_hi=rm_r.hi,
            esm3dg=re_r.value, e_lo=re_r.lo, e_hi=re_r.hi,
            delta=rm_r.value - re_r.value, d_lo=float(np.nanquantile(d_pg, 0.025)), d_hi=float(np.nanquantile(d_pg, 0.975)),
            p=boot_pvalue(d_pg, null=0.0, alternative='two-sided'), paired=True,
            leak=leak.get({'PG avg': 'PG avg', 'Stability': 'PG Stability'}.get(c, ''), ''),
        ))

    # MGnify & Rocklin rows from 05_mgnify tables
    for fname, metric in (('mgnify_models_pooled.csv', 'pooled rho'), ('mgnify_models_per_scaffold.csv', 'mean per-scaffold rho')):
        fp = results_dir('mgnify', create=False) / fname
        if not fp.exists():
            continue
        d_mg = pd.read_csv(fp)
        d_mg = d_mg[~d_mg['model'].str.contains('same ')]
        for ds in ('MGnify', 'Rocklin designs'):
            a, e = d_mg[(d_mg['dataset'] == ds) & (d_mg['model'] == 'ESM-MSR')], d_mg[(d_mg['dataset'] == ds) & (d_mg['model'] == 'ESM3dG')]
            if a.empty or e.empty:
                continue
            a_r, e_r = a.iloc[0], e.iloc[0]
            n_val = int(a_r['n_variants'] if 'n_variants' in a_r and pd.notna(a_r.get('n_variants')) else a_r['n_scaffolds'])
            rows.append(dict(
                group='MGnify / Rocklin (not held out for ESM3ΔG)', benchmark=ds, metric=metric, n=n_val,
                msr=a_r['rho'], msr_lo=a_r['lo'], msr_hi=a_r['hi'],
                esm3dg=e_r['rho'], e_lo=e_r['lo'], e_hi=e_r['hi'],
                delta=a_r['rho'] - e_r['rho'], d_lo=np.nan, d_hi=np.nan, p=np.nan, paired=False, leak='same source',
            ))

    T = pd.DataFrame(rows)
    atomic_to_csv(T, out / 'esm_msr_vs_esm3dg.csv', index=False, float_format='%.4f')

    headers = ['Benchmark', 'Metric', 'n', 'ESM-MSR\nρ [95% CI]', 'ESM3ΔG\nρ [95% CI]', 'Δρ = ESM-MSR − ESM3ΔG\n[95% CI, paired]', 'ESM3ΔG overlap\n(leak audit)']
    fmt_ci = lambda v, lo, hi: f'{v:.3f}  [{lo:.3f}, {hi:.3f}]' if np.isfinite(lo) else f'{v:.3f}'
    cells = [
        [
            r.benchmark, r.metric, f'{r.n:,}', fmt_ci(r.msr, r.msr_lo, r.msr_hi), fmt_ci(r.esm3dg, r.e_lo, r.e_hi),
            (f'{r.delta:+.3f}  [{r.d_lo:+.3f}, {r.d_hi:+.3f}]' if r.paired else f'{r.delta:+.3f}  (separate intervals)'),
            r.leak or '–',
        ]
        for r in T.itertuples()
    ]
    note = (
        f'ESM-MSR: deployed readout (WT-view on singles, Dual-view where multi-mutants are scored), seeds 1-3 averaged; ESM3ΔG: one run, direct prediction. '
        f'Δρ intervals: paired bootstrap (B = {B:,}, seeds resampled; mutation level for thermostability & DMS, domain level for Domainome, '
        'category-stratified assays × seeds for ProteinGym; MGnify & Rocklin: separate scaffold bootstraps). '
        'ESM3ΔG is fine-tuned on MGnify stability data (960,216 sequences), so MGnify & Rocklin are not held out for it. '
        'Green / red: Δρ interval excludes 0 (ESM-MSR higher / lower).'
    )

    md_lines = ['| ' + ' | '.join(h.replace('\n', ' ') for h in headers) + ' |', '|' + '---|' * len(headers)]
    last = None
    for r, row in zip(T.itertuples(), cells):
        if r.group != last:
            md_lines.append(f'| **{r.group}** |' + ' |' * (len(headers) - 1))
            last = r.group
        md_lines.append('| ' + ' | '.join(row) + ' |')
    atomic_write_text(out / 'esm_msr_vs_esm3dg.md', '\n'.join(md_lines) + '\n\n' + note + '\n')

    widths = [4.3, 2.0, 0.9, 2.3, 2.3, 3.0, 1.9]
    n_groups = T['group'].nunique()
    nrows = len(cells) + n_groups
    fig = plt.figure(figsize=(sum(widths) + 0.4, 0.34 * (nrows + 1.2) + 1.5))
    ax = fig.add_axes([0.2 / fig.get_figwidth(), 1.25 / fig.get_figheight(), sum(widths) / fig.get_figwidth(), 1 - 1.4 / fig.get_figheight()])
    ax.axis('off')
    body, kinds, last = [], [], None
    for r, row in zip(T.itertuples(), cells):
        if r.group != last:
            body.append([r.group] + [''] * (len(headers) - 1))
            kinds.append(('group', None))
            last = r.group
        body.append(row)
        kinds.append(('row', r))
    t = ax.table(cellText=body, colLabels=headers, loc='upper left', cellLoc='center', colLoc='center', colWidths=[w / sum(widths) for w in widths], bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor('#d0d0d0')
        c.set_linewidth(0.5)
        if i == 0:
            c.set_facecolor('#e6e6e6')
            c.set_text_props(fontweight='bold')
            continue
        kind, r_obj = kinds[i - 1]
        if kind == 'group':
            c.set_facecolor('#f0f0f0')
            c.set_edgecolor('#f0f0f0')
            if j == 0:
                c.set_text_props(ha='left', fontweight='bold')
                c._loc = 'left'
                c.PAD = 0.02
            continue
        c.set_facecolor('#ffffff')
        if j == 0:
            c.set_text_props(ha='left')
            c._loc = 'left'
            c.PAD = 0.04
        if j == 5 and r_obj.paired and np.isfinite(r_obj.d_lo) and (r_obj.d_lo > 0 or r_obj.d_hi < 0):
            c.set_facecolor('#d6ecd9' if r_obj.delta > 0 else '#f6d5d0')
    kw = dict(fontsize=8.2, color='#444444')
    fig.text(0.2 / fig.get_figwidth(), 1.1 / fig.get_figheight(), style.wrap_to_px(fig, note, 0.97 * fig.bbox.width, **kw), va='top', ha='left', **kw)
    style.save(fig, out / 'esm_msr_vs_esm3dg')
    return T


def main(argv: list[str] | None = None) -> int:
    ap = base_parser(STAGE, DESCRIPTION)
    ap.add_argument('--workers', type=int, default=4, help='Worker processes for paired bootstrap p-values')
    ap.add_argument('--only', choices=('all', 'figure3'), default='all', help='Optional substage selector')
    args = ap.parse_args(argv)
    B = resolve_b(args)

    D_th = run_summary_and_figure3(B=B)
    if args.only == 'figure3':
        return 0
    run_thermostability_pvalues(D_th, B=B, workers=args.workers)
    run_esm_msr_vs_esm3dg(B=B)
    return 0


if __name__ == '__main__':
    sys.exit(main())
