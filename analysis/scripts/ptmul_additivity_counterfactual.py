#!/usr/bin/env python3
"""Build Supplementary Tables S4d & S4e: Four-part PTMUL additivity vs. epistasis counterfactual
decomposition (6-group canonical hierarchy, mean +/- SD, B = 1,000, NO Overlap or dup RMSE_epi col)
and reconciled single-tabular audit of the 2 proteins excluded from the counterfactual (1CEY, 1CDC).

Reconciliation note (1CEY vs 1CDC):
  - 1CEY (11 variants): PTMUL multi-mutant entries are genuine (retained in curated PTMULC); the
    sign inversion (r = -0.998, slope = -0.99) originates from an inverted-sign single-mutant
    reference entry in s8754, affecting only the additive counterfactual lookup.
  - 1CDC (4 variants): Genuine PTMUL sign-inversion error (rho = -1.000); excluded from both the
    counterfactual cohort and curated PTMULC.

Exports (strictly inside worktree analysis/results/00_supplementary_figs/):
  - source_data/_table_S4d_ptmul_additivity_counterfactual_sourcedata.csv
  - source_data/_table_S4e_ptmul_excluded_proteins_sourcedata.csv
  - tables/table_S4d_ptmul_additivity_counterfactual_hr.tex
  - tables/table_S4e_ptmul_excluded_proteins.tex
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis.data import load_frame  # noqa: E402
from msr_analysis.paths import TASKS, atomic_to_csv, atomic_write_text  # noqa: E402
from msr_analysis.stats import model_family_for_seed_pairing, seed_weights_for_family  # noqa: E402
import _si_table_conventions as C  # noqa: E402
from _si_esm3_loaders import load_model_on_frame  # noqa: E402

warnings.filterwarnings('ignore')

SINGLE_DATASETS = ('s8754', 'q3421', 's2648', 'k2369', 's783', 's461', 'ssym', 's669', 'k3822')
ARTIFACT_PROTS = frozenset({'1CEY', '1CDC'})
ARTIFACT_META = [
    (
        '1CEY',
        r'\textit{E.\ coli} CheY',
        r's8754 single-mutant sign inversion (PTMUL genuine; retained in PTMULC)',
    ),
    (
        '1CDC',
        'CD2 domain 1',
        r'PTMUL multi-mutant sign inversion (sign-corrected/negated in curated PTMULC)',
    ),
]

# (canonical_model_key, view_annotation, key_add, key_dir, is_uncalibrated)
MODEL_SPECS: list[tuple[str, str, str, str, bool]] = [
    # Group 1: ESM-MSR
    ('ESM-MSR', 'WT / Dual', 'msrp0:wt', 'msrp0:comb', False),
    ('ESM-MSR (indep. mask.)', 'WT / Dual', 'si_msr_indep:wt', 'si_msr_indep:comb', False),
    ('ESM-MSR σ=0.5', 'WT / Dual', 'msrp0@0.5:wt', 'msrp0@0.5:comb', False),
    # Group 2: ESMC-MSR (exact 4 combinations)
    ('ESMC-600M-MSR', 'WT / Dual', 'si_esmc600:wt', 'si_esmc600:comb', False),
    ('ESMC-600M-MSR σ=0.5', 'WT / Dual', 'si_esmc600_s05:wt', 'si_esmc600_s05:comb', False),
    ('ESMC-6B-MSR', 'WT / Dual', 'si_esmc6b:wt', 'si_esmc6b:comb', False),
    ('ESMC-6B-MSR σ=0.5', 'WT / Dual', 'si_esmc6b_s05:wt', 'si_esmc6b_s05:comb', False),
    # Group 3: Zero-shot ESM
    ('ESM3-small-open', 'Masked / Indep.', 'msrrel@0:wt', 'msrrel@0:comb', True),
    # Group 4: Other zero-shot
    ('ProteinMPNN', r'One-shot / $N$-order', 'pmpnn+', 'pmpnn', True),
    ('ProSST', 'WT / Dual', 'prosst', 'prosst:comb', True),
    # Group 5: Other transfer learning (n=3 seeds)
    ('Mutate Everything', 'Stage 1 / Stage 2', 'me1', 'me2', False),
    ('ThermoMPNN', 'single / -D', 'tmpnn', 'tmpnnd', False),
    ('SPURS', 'single / -multi', 'spurs', 'spursm', False),
    # Group 6: All other models
    ('GeoDDG-3D', 'summed / direct', 'geoddg+', 'geoddg', False),
    ('ESM3ΔG', 'summed / direct', 'esm3dg+', 'esm3dg', False),
    ('Rosetta', 'summed / direct', 'rosetta+', 'rosetta', False),
]


def _seed_sd(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if len(a) >= 2 else float('nan')


def _build_single_lookup() -> dict[tuple[str, int, str, str], float]:
    lookup: dict[tuple[str, int, str, str], list[float]] = {}
    for ds in SINGLE_DATASETS:
        p = TASKS / f'{ds}.csv.gz'
        if not p.exists():
            continue
        d = pd.read_csv(p, usecols=lambda c: c in ('ref_seq', 'wt_seq', 'mut_type', 'truth'), low_memory=False)
        seq_col = 'ref_seq' if 'ref_seq' in d.columns else 'wt_seq'
        for seq, mut, yv in zip(d[seq_col], d['mut_type'], d['truth']):
            if not np.isfinite(yv):
                continue
            mm = re.match(r'^([A-Z])(\d+)([A-Z])$', str(mut).strip())
            if mm:
                lookup.setdefault((str(seq), int(mm.group(2)), mm.group(1), mm.group(3)), []).append(float(yv))
    return {k: float(np.median(v)) for k, v in lookup.items()}


def _load_matched_ptmul():
    t = pd.read_csv(TASKS / 'ptmul.csv.gz', low_memory=False)
    fr = load_frame('ptmul')
    for m_load, prefix in (
        ('ESM-MSR (indep. mask.)', 'si_msr_indep'),
        ('ESMC-600M-MSR', 'si_esmc600'),
        ('ESMC-600M-MSR σ=0.5', 'si_esmc600_s05'),
        ('ESMC-6B-MSR', 'si_esmc6b'),
        ('ESMC-6B-MSR σ=0.5', 'si_esmc6b_s05'),
    ):
        ld = load_model_on_frame(fr, 'ptmul', m_load)
        if ld and 'wt' in ld and 'comb' in ld:
            fr.preds[f'{prefix}:wt'] = ld['wt']
            fr.preds[f'{prefix}:comb'] = ld['comb']

    assert (t['id'].astype(str).to_numpy() == fr.spine['id'].astype(str).to_numpy()).all()
    pt = t.copy()
    pt['y'] = fr.spine['y'].to_numpy(float)

    single_mean = _build_single_lookup()
    add_exp = []
    for r in pt.itertuples():
        parts = str(r.mut_type).split(':')
        vals = []
        for p in parts:
            mm = re.match(r'^([A-Z])(\d+)([A-Z])$', p.strip())
            if mm:
                k = (str(r.ref_seq), int(mm.group(2)), mm.group(1), mm.group(3))
                if k in single_mean:
                    vals.append(single_mean[k])
        add_exp.append(float(np.sum(vals)) if len(vals) == len(parts) else np.nan)
    pt['ddG_add_exp'] = add_exp
    pt['epi_exp'] = pt['y'] - pt['ddG_add_exp']
    return pt, fr, single_mean


def _seed_stats_rho_rmse(arr2d: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float]:
    rhos, rmses = [], []
    for s in range(arr2d.shape[0]):
        p = arr2d[s]
        ok = np.isfinite(p) & np.isfinite(target)
        rhos.append(float(spearmanr(p[ok], target[ok])[0]))
        rmses.append(float(np.sqrt(np.mean((p[ok] - target[ok]) ** 2))))
    return float(np.mean(rhos)), _seed_sd(rhos), float(np.mean(rmses)), _seed_sd(rmses)


def evaluate_subset(pt: pd.DataFrame, fr, mask: np.ndarray, B: int, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    sub = pt.loc[mask].copy()
    idx = sub.index.to_numpy()
    y = sub['y'].to_numpy(float)
    ya = sub['ddG_add_exp'].to_numpy(float)
    ye = sub['epi_exp'].to_numpy(float)
    n = len(idx)

    r0_add = float(spearmanr(ya, y)[0])
    rm0_add = float(np.sqrt(np.mean((ya - y) ** 2)))
    r0_epi = float(spearmanr(ye, y)[0])
    r_add_epi = float(pearsonr(ya, ye)[0])

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(B, n))

    r0_b = np.array([spearmanr(ya[bi], y[bi])[0] for bi in boot_idx], dtype=float)
    rm0_b = np.array([np.sqrt(np.mean((ya[bi] - y[bi]) ** 2)) for bi in boot_idx], dtype=float)

    oracle_info = dict(
        n_variants=int(n),
        n_proteins=int(sub['code'].nunique()),
        B=int(B),
        oracle_add_rho=r0_add,
        oracle_add_rmse=rm0_add,
        oracle_epi_rho=r0_epi,
        pearson_add_vs_epi=r_add_epi,
    )

    rows = []
    for model_key, view_ann, ka, kd, is_uncal in MODEL_SPECS:
        if ka not in fr.preds or kd not in fr.preds:
            continue
        pa = np.atleast_2d(np.asarray(fr.preds[ka], dtype=float))[:, idx]
        pd_ = np.atleast_2d(np.asarray(fr.preds[kd], dtype=float))[:, idx]
        if pa.shape[0] != pd_.shape[0]:
            ns = max(pa.shape[0], pd_.shape[0])
            if pa.shape[0] == 1:
                pa = np.repeat(pa, ns, axis=0)
            if pd_.shape[0] == 1:
                pd_ = np.repeat(pd_, ns, axis=0)
        ns = pa.shape[0]
        pe = pd_ - pa

        ra, ra_sd, rma, rma_sd = _seed_stats_rho_rmse(pa, y)
        rd, rd_sd, rmd, rmd_sd = _seed_stats_rho_rmse(pd_, y)
        r_ate, r_ate_sd, rm_ate, rm_ate_sd = _seed_stats_rho_rmse(pa + ye[None, :], y)
        r_tae, r_tae_sd, rm_tae, rm_tae_sd = _seed_stats_rho_rmse(ya[None, :] + pe, y)
        re_, re_sd, rme, rme_sd = _seed_stats_rho_rmse(pe, ye)

        # Paired mutation x seed bootstrap for (True_add + model_epi) vs True_add oracle
        y_comb = ya[None, :] + pe
        r_b = np.empty((B, ns), dtype=float)
        rm_b = np.empty((B, ns), dtype=float)
        for s in range(ns):
            yc = y_comb[s]
            for b in range(B):
                bi = boot_idx[b]
                r_b[b, s] = spearmanr(yc[bi], y[bi])[0]
                rm_b[b, s] = np.sqrt(np.mean((yc[bi] - y[bi]) ** 2))
        if ns == 1:
            r_w = r_b[:, 0]
            rm_w = rm_b[:, 0]
        else:
            sw = seed_weights_for_family(model_family_for_seed_pairing(model_key), ns, B, base_seed=seed)
            r_w = (r_b * sw).sum(axis=1)
            rm_w = (rm_b * sw).sum(axis=1)

        dr_boot = r_w - r0_b
        drm_boot = rm_w - rm0_b
        p_dr_improve = float((np.sum(dr_boot <= 0.0) + 1) / (B + 1))
        p_drm_improve = float((np.sum(drm_boot >= 0.0) + 1) / (B + 1))
        leaked = C.is_leaked(model_key, 'ptmul', canonical_megascale=False)

        rows.append(dict(
            model=model_key,
            view_ann=view_ann,
            group=C.model_group(model_key),
            n_seeds=int(ns),
            leaked=bool(leaked),
            is_uncalibrated=bool(is_uncal),
            add_rho=ra, add_rho_sd=ra_sd, add_rmse=rma, add_rmse_sd=rma_sd,
            dir_rho=rd, dir_rho_sd=rd_sd, dir_rmse=rmd, dir_rmse_sd=rmd_sd,
            add_plus_true_epi_rho=r_ate, add_plus_true_epi_rho_sd=r_ate_sd,
            add_plus_true_epi_rmse=rm_ate, add_plus_true_epi_rmse_sd=rm_ate_sd,
            true_add_plus_model_epi_rho=r_tae, true_add_plus_model_epi_rho_sd=r_tae_sd,
            true_add_plus_model_epi_rmse=rm_tae, true_add_plus_model_epi_rmse_sd=rm_tae_sd,
            delta_rho_vs_true_add=r_tae - r0_add,
            delta_rho_ci_lo=float(np.quantile(dr_boot, 0.025)),
            delta_rho_ci_hi=float(np.quantile(dr_boot, 0.975)),
            delta_rho_p_improve=p_dr_improve,
            delta_rmse_vs_true_add=rm_tae - rm0_add,
            delta_rmse_ci_lo=float(np.quantile(drm_boot, 0.025)),
            delta_rmse_ci_hi=float(np.quantile(drm_boot, 0.975)),
            delta_rmse_p_improve=p_drm_improve,
            naive_epi_rho=re_, naive_epi_rho_sd=re_sd,
            naive_epi_rmse=rme, naive_epi_rmse_sd=rme_sd,
        ))

    df = pd.DataFrame(rows)
    df['_sort'] = [C.canonical_sort_key(m) for m in df['model']]
    df = df.sort_values('_sort').drop(columns=['_sort']).reset_index(drop=True)
    return oracle_info, df


def _sig_mark(p: float, improved: bool) -> str:
    if not improved or not np.isfinite(p):
        return ''
    if p <= 0.001:
        return r'$^{\ddagger\ddagger}$'
    if p <= 0.01:
        return r'$^{\ddagger}$'
    if p <= 0.05:
        return r'$^{\S}$'
    return ''


def build_latex_table(oracle_clean: dict, df_clean: pd.DataFrame, oracle_all: dict) -> str:
    # 12 columns total (dropped Overlap col & duplicate naive_epi_rmse col == true_add_plus_model_epi_rmse)
    n_cols = 12
    row_dicts = df_clean.to_dict(orient='records')
    uncal_mask = [bool(r['is_uncalibrated']) for r in row_dicts]

    b_add_r = C.bold_best_clean(row_dicts, 'add_rho', higher_is_better=True, decimals=3)
    b_add_e = C.bold_best_clean(row_dicts, 'add_rmse', higher_is_better=False, decimals=2, exclude_mask=uncal_mask)
    b_dir_r = C.bold_best_clean(row_dicts, 'dir_rho', higher_is_better=True, decimals=3)
    b_dir_e = C.bold_best_clean(row_dicts, 'dir_rmse', higher_is_better=False, decimals=2, exclude_mask=uncal_mask)
    b_ate_r = C.bold_best_clean(row_dicts, 'add_plus_true_epi_rho', higher_is_better=True, decimals=3)
    b_ate_e = C.bold_best_clean(row_dicts, 'add_plus_true_epi_rmse', higher_is_better=False, decimals=2, exclude_mask=uncal_mask)
    b_tae_r = C.bold_best_clean(row_dicts, 'true_add_plus_model_epi_rho', higher_is_better=True, decimals=3)
    b_tae_e = C.bold_best_clean(row_dicts, 'true_add_plus_model_epi_rmse', higher_is_better=False, decimals=2, exclude_mask=uncal_mask)
    b_dr = C.bold_best_clean(row_dicts, 'delta_rho_vs_true_add', higher_is_better=True, decimals=3)
    b_de = C.bold_best_clean(row_dicts, 'delta_rmse_vs_true_add', higher_is_better=False, decimals=2, exclude_mask=uncal_mask)
    b_epi_r = C.bold_best_clean(row_dicts, 'naive_epi_rho', higher_is_better=True, decimals=3)

    body_rows: list[str] = []
    prev_grp = None
    for i, r in enumerate(row_dicts):
        m = str(r['model'])
        base_lbl = C.standardize_model_name(m, leaked=bool(r['leaked']))
        if r['is_uncalibrated']:
            base_lbl += r'$^\dagger$'
        disp = f"{base_lbl} ({r['view_ann']})"
        dr_mark = _sig_mark(float(r['delta_rho_p_improve']), float(r['delta_rho_vs_true_add']) > 0)
        de_mark = _sig_mark(float(r['delta_rmse_p_improve']), float(r['delta_rmse_vs_true_add']) < 0)
        cells = [
            disp,
            C.fmt_val_sd(r['add_rho'], r['add_rho_sd'], digits=3, bold=(i in b_add_r)),
            C.fmt_val_sd(r['add_rmse'], r['add_rmse_sd'], digits=2, bold=(i in b_add_e)),
            C.fmt_val_sd(r['dir_rho'], r['dir_rho_sd'], digits=3, bold=(i in b_dir_r)),
            C.fmt_val_sd(r['dir_rmse'], r['dir_rmse_sd'], digits=2, bold=(i in b_dir_e)),
            C.fmt_val_sd(r['add_plus_true_epi_rho'], r['add_plus_true_epi_rho_sd'], digits=3, bold=(i in b_ate_r)),
            C.fmt_val_sd(r['add_plus_true_epi_rmse'], r['add_plus_true_epi_rmse_sd'], digits=2, bold=(i in b_ate_e)),
            C.fmt_val_sd(r['true_add_plus_model_epi_rho'], r['true_add_plus_model_epi_rho_sd'], digits=3, bold=(i in b_tae_r)),
            C.fmt_val_sd(r['true_add_plus_model_epi_rmse'], r['true_add_plus_model_epi_rmse_sd'], digits=2, bold=(i in b_tae_e)),
            C.fmt_val_sd(r['delta_rho_vs_true_add'], None, digits=3, bold=(i in b_dr), signed=True, suffix=dr_mark),
            C.fmt_val_sd(r['delta_rmse_vs_true_add'], None, digits=2, bold=(i in b_de), signed=True, suffix=de_mark),
            C.fmt_val_sd(r['naive_epi_rho'], r['naive_epi_rho_sd'], digits=3, bold=(i in b_epi_r), signed=True),
        ]
        prev_grp = C.append_grouped_row(
            body_rows, prev_grp, m, ' & '.join(cells) + r' \\', n_cols=n_cols, canonical=False,
        )

    # Trailing oracle reference rows (Contract #1)
    r0 = oracle_clean['oracle_add_rho']
    rm0 = oracle_clean['oracle_add_rmse']
    re0 = oracle_clean['oracle_epi_rho']
    body_rows.extend([
        r'\midrule',
        rf'\textit{{Experimental additive oracle}} ($\sum_i \Delta\Delta G_i$) & {r0:.3f} & {rm0:.2f} & ' + ' & '.join([C.MISSING_NA] * 9) + r' \\',
        rf'\textit{{Experimental epistasis alone}} ($\delta\Delta\Delta G_{{\mathrm{{exp}}}}$) & {re0:.3f} & ' + ' & '.join([C.MISSING_NA] * 10) + r' \\',
    ])

    B = oracle_clean['B']
    b_tex = f'{B:,}'.replace(',', '{,}')
    n_c = oracle_clean['n_variants']
    n_p = oracle_clean['n_proteins']
    r_ae = oracle_clean['pearson_add_vs_epi']
    r0_all = oracle_all['oracle_add_rho']
    n_all = oracle_all['n_variants']

    caption_body = C.build_standard_caption(
        (
            rf'Additivity vs.\ epistasis counterfactual decomposition across $n={n_c}$ PTMUL multi-mutant variants ({n_p} proteins) '
            rf'with all constituent single mutants measured in $\Delta\Delta G$ (kcal/mol) sets (excluding 15 sign-inverted variants in \texttt{{1CEY}}/\texttt{{1CDC}}, '
            rf'Table~\ref{{tab:si_ptmul_excluded_prots}}; retaining all $n={n_all}$ yields oracle $\rho={r0_all:.3f}$; compensating epistasis $r={r_ae:.2f}$). '
            r'Columns compare additive sum ($\widehat{\Delta\Delta G}_{\mathrm{add}}$), direct multi-mutant ($\widehat{\Delta\Delta G}_{\mathrm{multi}}$), '
            r'model additive + true $\delta\Delta\Delta G$, true additive + model $\widehat{\delta\Delta\Delta G}$ (whose RMSE equals $\mathrm{RMSE}(\widehat{\delta\Delta\Delta G}, \delta\Delta\Delta G_{\mathrm{exp}})$), '
            r'gain vs.\ additive oracle ($\Delta\rho$, $\Delta$RMSE), and direct naive $\rho_{\mathrm{epi}}$.'
        ),
        metrics_note=r'Values report mean $\pm$ SD across independent training seeds ($n=3$ for transfer-learned models; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).',
        bootstrap_note=(
            rf'Improvement vs.\ additive oracle via paired mutation $\times$ seed bootstrap ($B={b_tex}$): '
            r'$^{\S}p \le 0.05$, $^{\ddagger}p \le 0.01$, $^{\ddagger\ddagger}p \le 0.001$.'
        ),
        leak_note=(
            r'Best clean value per column is bolded (RMSE among calibrated kcal/mol models); '
            r'$^*$ marks PTMUL training overlap (Table~\ref{tab:si_leakage_audit_main}, excluded from bolding); '
            r'$^\dagger$ marks uncalibrated log-odds models.'
        ),
    )
    return C.render_table(
        caption_title='Four-Part Additivity vs.\\ Epistasis Counterfactual Decomposition on PTMUL',
        caption_body=caption_body,
        label='tab:si_ptmul_counterfactual',
        col_spec='l' + 'c' * (n_cols - 1),
        header_lines=[
            (
                r'{} & \multicolumn{2}{c}{Model add.} & \multicolumn{2}{c}{Direct multi} '
                r'& \multicolumn{2}{c}{Model add.\ + true $\delta\Delta\Delta G$} '
                r'& \multicolumn{2}{c}{True add.\ + model $\widehat{\delta\Delta\Delta G}$} '
                r'& \multicolumn{2}{c}{$\Delta$ vs.\ oracle} & \multicolumn{1}{c}{Naive} \\'
            ),
            r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-12}',
            r'Model (add.\ / multi) & $\rho$ & RMSE & $\rho$ & RMSE & $\rho$ & RMSE & $\rho$ & RMSE & $\Delta\rho$ & $\Delta$RMSE & $\rho_{\mathrm{epi}}$ \\',
        ],
        body_rows=body_rows,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3pt',
    )


def build_excluded_proteins_table(
    pt: pd.DataFrame, single_mean: dict[tuple[str, int, str, str], float]
) -> tuple[str, pd.DataFrame]:
    """Single clean tabular auditing the 2 proteins excluded from the PTMUL counterfactual,
    reconciling 1CEY (s8754 single-mutant inversion; retained in PTMULC) vs 1CDC (PTMUL inversion; sign-corrected/negated in PTMULC)."""
    body_rows: list[str] = []
    src_records: list[dict] = []

    def _fm(x: float, d: int = 2) -> str:
        return f'$-${abs(x):.{d}f}' if x < 0 else f'+{x:.{d}f}'

    for p_idx, (code, pname, diag) in enumerate(ARTIFACT_META):
        g = pt[(pt['code'] == code) & np.isfinite(pt['ddG_add_exp'].to_numpy(float))].copy()
        yv = g['y'].to_numpy(float)
        ya = g['ddG_add_exp'].to_numpy(float)
        rmse = float(np.sqrt(np.mean((yv - ya) ** 2)))
        rp = float(pearsonr(ya, yv)[0])
        rs = float(spearmanr(ya, yv)[0])
        slope = float(np.polyfit(ya, yv, 1)[0])
        if p_idx > 0:
            body_rows.append(r'\midrule')
        rp_s = f'{rp:+.3f}'
        rs_s = f'{rs:+.3f}'
        sl_s = f'{slope:+.2f}'
        hdr_txt = (
            rf'\textbf{{\texttt{{{code}}} ({pname}; $n={len(g)}$, RMSE $={rmse:.2f}$, $r={rp_s}$, $\rho={rs_s}$, slope $={sl_s}$)}} '
            rf'--- \textit{{{diag}}}'
        )
        body_rows.append(rf'\multicolumn{{5}}{{@{{}}l}}{{{hdr_txt}}} \\')

        for r in g.itertuples():
            parts = str(r.mut_type).split(':')
            singles_parts = []
            for p_str in parts:
                mm = re.match(r'^([A-Z])(\d+)([A-Z])$', p_str.strip())
                if mm:
                    k = (str(r.ref_seq), int(mm.group(2)), mm.group(1), mm.group(3))
                    sv = single_mean[k]
                    singles_parts.append(f'{p_str} ({sv:+.2f})')
            singles_txt = ' + '.join(singles_parts)
            body_rows.append(
                f'\\texttt{{{r.mut_type}}} & {_fm(r.y)} & {_fm(r.ddG_add_exp)} & '
                f'{_fm(r.epi_exp)} & {{\\scriptsize {singles_txt}}} \\\\'
            )
            src_records.append(dict(
                pdb=code,
                protein=pname.replace(r'\textit{', '').replace('}', '').replace(r'.\ ', '. '),
                diagnosis=diag,
                mut_type=str(r.mut_type),
                ptmul_ddG=float(r.y),
                sum_single_ddG=float(r.ddG_add_exp),
                residual_epi=float(r.epi_exp),
                constituent_singles=singles_txt,
                protein_rmse=rmse,
                protein_pearson_r=rp,
                protein_spearman_rho=rs,
                protein_slope=slope,
            ))

    n_excl = len(src_records)
    caption_body = (
        rf'Variant-level listing of the {n_excl} variants across two proteins (\texttt{{1CEY}}, \texttt{{1CDC}}) excluded from the $n=676$ matched PTMUL '
        rf'set to form the $n=661$ clean counterfactual cohort in Table~\ref{{tab:si_ptmul_counterfactual}} (constituent single medians $\sum\Delta\Delta G_i$ '
        r'drawn strictly from $\Delta\Delta G$ kcal/mol sets, excluding \texttt{s571} $\Delta T_m$). '
        r'Note the provenance distinction reconciled with Table~\ref{tab:si_ptmulc_m1261c_curation}: '
        r'\texttt{1CEY} ($n=11$) reflects a sign inversion in the \texttt{s8754} single-mutant reference lookup (PTMUL multi-mutant values are genuine and retained in curated PTMULC), '
        r'whereas \texttt{1CDC} ($n=4$) is a genuine PTMUL multi-mutant sign-inversion error (excluded from the counterfactual here, and sign-corrected via negation in curated PTMULC).'
    )
    tex = C.render_table(
        caption_title=rf'Audit of Proteins Excluded from the PTMUL Counterfactual (\texttt{{1CEY}}, \texttt{{1CDC}}; $n={n_excl}$ Variants)',
        caption_body=caption_body,
        label='tab:si_ptmul_excluded_prots',
        col_spec='lcccl',
        header_lines=[
            r'Mutation & PTMUL $\Delta\Delta G_{\mathrm{multi}}$ (kcal/mol) & $\sum\Delta\Delta G_i$ (kcal/mol) & $\delta\Delta\Delta G$ (kcal/mol) & Constituent singles (kcal/mol) \\',
        ],
        body_rows=body_rows,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='4pt',
    )
    return tex, pd.DataFrame(src_records)


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate Supplementary Tables S4d & S4e (PTMUL additivity counterfactual & excluded proteins).')
    ap.add_argument('--B', type=int, default=1000, help='Paired mutation x seed bootstrap replicates.')
    ap.add_argument('--fast', action='store_true', help='Draft mode (B = 100).')
    args = ap.parse_args()
    B = 100 if args.fast else int(args.B)

    pt, fr, single_mean = _load_matched_ptmul()
    mask_all = np.isfinite(pt['ddG_add_exp'].to_numpy(float))
    mask_clean = mask_all & (~pt['code'].isin(ARTIFACT_PROTS).to_numpy())

    print(f'[ptmul_cf] Running B={B} paired bootstrap on clean matched (n={mask_clean.sum()}) and all matched (n={mask_all.sum()})...', flush=True)
    oracle_clean, df_clean = evaluate_subset(pt, fr, mask_clean, B=B, seed=42)
    oracle_all, df_all = evaluate_subset(pt, fr, mask_all, B=B, seed=42)

    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    C.SUPP_SRC.mkdir(parents=True, exist_ok=True)

    atomic_to_csv(df_clean, C.SUPP_SRC / '_table_S4d_ptmul_additivity_counterfactual_sourcedata.csv', index=False, float_format='%.5f')
    tex_body = build_latex_table(oracle_clean, df_clean, oracle_all)
    tex_out = C.TABLES_DIR / 'table_S4d_ptmul_additivity_counterfactual_hr.tex'
    atomic_write_text(tex_out, tex_body)
    print(f'Wrote LaTeX table: {tex_out} ({len(df_clean)} models, B={B})', flush=True)

    tex_s4e, df_s4e = build_excluded_proteins_table(pt, single_mean)
    atomic_to_csv(df_s4e, C.SUPP_SRC / '_table_S4e_ptmul_excluded_proteins_sourcedata.csv', index=False, float_format='%.5f')
    tex_s4e_out = C.TABLES_DIR / 'table_S4e_ptmul_excluded_proteins.tex'
    atomic_write_text(tex_s4e_out, tex_s4e)
    print(f'Wrote LaTeX table: {tex_s4e_out}', flush=True)


if __name__ == '__main__':
    main()
