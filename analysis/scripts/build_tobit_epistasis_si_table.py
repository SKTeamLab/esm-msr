#!/usr/bin/env python3
"""Build concise SI Table S3e comparing non-Tobit vs. Tobit-retrained transfer-learning models
on Homology-Restricted MegaScale test doubles (13 domains, n = 13,319 doubles; 12,455 with both
constituent singles measured; 7,405 unsaturated with dG_add > 0).

Columns (narrow 7-column layout using per-domain mean RMSE matching Doubles rho and Table S2b):
  Model | Doubles rho | Floor-corr. rho (epi_beyond_rho) | Mut. inter. all (epi_cell_mag) |
  Mut. inter. dG_add > 0 | Doubles ddG RMSE (unlinked) | Doubles ddG RMSE (Tobit-linked)

Outputs:
  analysis/results/00_supplementary_figs/tables/table_S3e_tobit_baselines_epistasis_hr.tex
  analysis/results/00_supplementary_figs/tables/_tobit_baselines_epistasis_summary.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd

_SCRIPTS = Path(__file__).resolve().parent
_ANALYSIS = _SCRIPTS.parent
_REPO = _ANALYSIS.parent
for _p in (str(_REPO / 'src'), str(_ANALYSIS), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr.val_stats import tobit_link
from msr_analysis import epistasis as EPI_LIB
from msr_analysis.data import _align_id, load_frame
from msr_analysis.final_runs import load_final_frame
from msr_analysis.paths import BASE, SUPPLEMENTARY_FIGS_DIR, atomic_to_csv, atomic_write_text
from msr_analysis.tobit import TOBIT

TDIR = BASE / 'retrained' / 'tobit'
TABLES_DIR = SUPPLEMENTARY_FIGS_DIR / 'tables'


def _canon_mut(m: str) -> str:
    return ':'.join(sorted(str(m).strip().split(':')))


def _align_me_multi(csv_paths: list[Path], codes: np.ndarray, muts: np.ndarray) -> np.ndarray:
    lut_raw: dict[str, float] = {}
    lut_can: dict[str, float] = {}
    for p in csv_paths:
        d = pd.read_csv(p, low_memory=False)
        for pid, mi, sc in zip(d['pdb_id'].astype(str), d['mut_info'].astype(str), d['scores'].to_numpy(dtype=float)):
            kr = f'{pid}__{mi}'
            kc = f'{pid}__{_canon_mut(mi)}'
            if kr not in lut_raw:
                lut_raw[kr] = sc
            if kc not in lut_can:
                lut_can[kc] = sc
    return np.array(
        [lut_raw.get(f'{c}__{m}', lut_can.get(f'{c}__{_canon_mut(m)}', np.nan)) for c, m in zip(codes, muts)],
        dtype=float,
    )


def _fmt_pm(mean: float, sd: float, *, bold: bool = False) -> str:
    m_s = f'{mean:.3f}'.replace('-', '$-$')
    sd_s = f'{sd:.3f}'[1:] if sd < 1.0 else f'{sd:.3f}'
    txt = f'{m_s}$\\!{{\\pm}}\\!${sd_s}'
    return f'\\textbf{{{txt}}}' if bold else txt


def main() -> int:
    fr = load_frame('tsuboyama_capped_test', heldout=True)
    sp = fr.spine
    ids = sp['id'].astype(str).to_numpy(dtype=object)
    codes = sp['code'].astype(str).to_numpy()
    muts = sp['mut'].astype(str).to_numpy()
    use = sp['use'].to_numpy(dtype=bool)
    mask_d = use & (sp['n_mut'].to_numpy(dtype=int) == 2)
    idx_d = np.flatnonzero(mask_d)
    sp_d = sp.iloc[idx_d]
    y_d = sp_d['y'].to_numpy(dtype=float)
    dg_d = sp_d['dG_wt'].to_numpy(dtype=float)
    grp_d = sp_d['group'].to_numpy()

    tmpnn_t_s, tmpnn_t_d, spurs_t_s, spurs_t_d, me_t_st1, me_t_st2 = [], [], [], [], [], []
    for s in (1, 2, 3):
        dt = pd.read_csv(TDIR / f'thermompnn_tobit_s{s}/predictions_test.csv', low_memory=False)
        kt = (dt['code'].astype(str) + '_' + dt['mut_type'].astype(str)).to_numpy(dtype=object)
        tmpnn_t_s.append(_align_id(ids, kt, dt['pred_single_additive'].to_numpy(dtype=float)))
        tmpnn_t_d.append(_align_id(ids, kt, dt['pred_combined'].to_numpy(dtype=float)))

        ds = pd.read_csv(TDIR / f'spurs_tobit_s{s}/tsuboyama_test.csv', low_memory=False)
        ks = ds['uid'].astype(str).to_numpy(dtype=object)
        spurs_t_s.append(_align_id(ids, ks, ds['SPURS_single_additive'].to_numpy(dtype=float)))
        spurs_t_d.append(_align_id(ids, ks, ds['SPURS_multi'].to_numpy(dtype=float)))

        p1 = [
            TDIR / f'me_tobit_st1_s{s}/results_oct06_capped_allbl_test.csv',
            TDIR / f'me_tobit_st1_s{s}/results_oct06_capped_allbl_testcomp.csv',
        ]
        p2 = [
            TDIR / f'me_tobit_st2_s{s}/results_oct06_capped_allbl_test.csv',
            TDIR / f'me_tobit_st2_s{s}/results_oct06_capped_allbl_testcomp.csv',
        ]
        me_t_st1.append(_align_me_multi(p1, codes, muts))
        me_t_st2.append(_align_me_multi(p2, codes, muts))

    tmpnn_t_s, tmpnn_t_d = np.vstack(tmpnn_t_s), np.vstack(tmpnn_t_d)
    spurs_t_s, spurs_t_d = np.vstack(spurs_t_s), np.vstack(spurs_t_d)
    me_t_st1, me_t_st2 = np.vstack(me_t_st1), np.vstack(me_t_st2)

    ff = load_final_frame('tsuboyama_capped_test', families=['FINAL_p0_naive_norank', 'FINAL_p0_norank', 'FINAL_p0'])
    h_link = tobit_link(**TOBIT)

    groups = [
        (
            r'ESM-MSR ($n=3$ seeds)',
            [
                ('ESM-MSR (naive MSE, no rank)', ff.preds['FINAL_p0_naive_norank:wt'], ff.preds['FINAL_p0_naive_norank:comb']),
                ('ESM-MSR (Tobit, no rank)', ff.preds['FINAL_p0_norank:wt'], ff.preds['FINAL_p0_norank:comb']),
                ('ESM-MSR (Tobit + ListMLE)', ff.preds['FINAL_p0:wt'], ff.preds['FINAL_p0:comb']),
            ],
        ),
        (
            r'Mutate Everything, Stage 2 ($n=3$ seeds)',
            [
                ('Mutate Everything (Huber)', fr.preds['me1'], fr.preds['me2']),
                ('Mutate Everything (Tobit)', me_t_st1, me_t_st2),
            ],
        ),
        (
            r'ThermoMPNN-D ($n=3$ seeds)',
            [
                ('ThermoMPNN-D (MSE)', fr.preds['tmpnn'], fr.preds['tmpnnd']),
                ('ThermoMPNN-D (Tobit)', tmpnn_t_s, tmpnn_t_d),
            ],
        ),
        (
            r'SPURS-multi ($n=3$ seeds)',
            [
                ('SPURS-multi (MSE)', fr.preds['spurs'], fr.preds['spursm']),
                ('SPURS-multi (Tobit)', spurs_t_s, spurs_t_d),
            ],
        ),
    ]

    records = []
    for g_idx, (g_title, items) in enumerate(groups):
        for label, wt3, cb3 in items:
            rh_u, rh_l, by, cm, cm0, rm_dom_u, rm_dom_l, rm_pool_u, rm_pool_l = ([] for _ in range(9))
            for s in range(3):
                p_u = cb3[s, idx_d]
                p_l = h_link(dg_d + p_u) - dg_d
                ok_u = np.isfinite(p_u) & np.isfinite(y_d)
                ok_l = np.isfinite(p_l) & np.isfinite(y_d)
                rm_pool_u.append(float(np.sqrt(np.mean((p_u[ok_u] - y_d[ok_u]) ** 2))))
                rm_pool_l.append(float(np.sqrt(np.mean((p_l[ok_l] - y_d[ok_l]) ** 2))))

                df_u = pd.DataFrame({'g': grp_d, 'y': y_d, 'pu': p_u, 'pl': p_l})
                ru_g, rl_g, rmu_g, rml_g = [], [], [], []
                for _, sub in df_u.groupby('g'):
                    if len(sub) < 5:
                        continue
                    ru_g.append(sub['pu'].corr(sub['y'], method='spearman'))
                    rl_g.append(sub['pl'].corr(sub['y'], method='spearman'))
                    rmu_g.append(float(np.sqrt(np.mean((sub['pu'] - sub['y']) ** 2))))
                    rml_g.append(float(np.sqrt(np.mean((sub['pl'] - sub['y']) ** 2))))
                rh_u.append(float(np.nanmean(ru_g)))
                rh_l.append(float(np.nanmean(rl_g)))
                rm_dom_u.append(float(np.nanmean(rmu_g)))
                rm_dom_l.append(float(np.nanmean(rml_g)))

                tbl = EPI_LIB.make_epi_table(sp, wt3[s], cb3[s], cb3[s], heads=('comb', 'add'), link=None)
                ex = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
                by.append(float(ex['beyond_rho']))
                cm.append(float(ex['cell_mag_pooled']))
                cm0.append(float(ex['cell_mag_pooled_sub0']))

            records.append(dict(
                group_idx=g_idx,
                group=g_title,
                model=label,
                doubles_rho_mean=float(np.mean(rh_u)),
                doubles_rho_sd=float(np.std(rh_u, ddof=1)),
                doubles_rho_linked_mean=float(np.mean(rh_l)),
                doubles_rho_linked_sd=float(np.std(rh_l, ddof=1)),
                epi_beyond_rho_mean=float(np.mean(by)),
                epi_beyond_rho_sd=float(np.std(by, ddof=1)),
                epi_cell_mag_mean=float(np.mean(cm)),
                epi_cell_mag_sd=float(np.std(cm, ddof=1)),
                epi_cell_mag_gt0_mean=float(np.mean(cm0)),
                epi_cell_mag_gt0_sd=float(np.std(cm0, ddof=1)),
                rmse_dom_unl_mean=float(np.mean(rm_dom_u)),
                rmse_dom_unl_sd=float(np.std(rm_dom_u, ddof=1)),
                rmse_dom_link_mean=float(np.mean(rm_dom_l)),
                rmse_dom_link_sd=float(np.std(rm_dom_l, ddof=1)),
                rmse_pool_unl_mean=float(np.mean(rm_pool_u)),
                rmse_pool_unl_sd=float(np.std(rm_pool_u, ddof=1)),
                rmse_pool_link_mean=float(np.mean(rm_pool_l)),
                rmse_pool_link_sd=float(np.std(rm_pool_l, ddof=1)),
            ))

    df = pd.DataFrame(records)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / '_tobit_baselines_epistasis_summary.csv'
    atomic_to_csv(df, csv_path, index=False, float_format='%.5f')

    # Column best indices (higher better for rho/epistasis, lower better for RMSE)
    col_specs = [
        ('doubles_rho', True),
        ('epi_beyond_rho', True),
        ('epi_cell_mag', True),
        ('epi_cell_mag_gt0', True),
        ('rmse_dom_unl', False),
        ('rmse_dom_link', False),
    ]
    best_vals = {
        c: (float(df[f'{c}_mean'].max()) if hi else float(df[f'{c}_mean'].min()))
        for c, hi in col_specs
    }

    body_lines: list[str] = []
    prev_g = None
    for _, r in df.iterrows():
        if prev_g is not None and r['group_idx'] != prev_g:
            body_lines.append(r'\midrule')
        if r['group_idx'] != prev_g:
            body_lines.append(rf'\multicolumn{{7}}{{@{{}}l}}{{\textit{{{r["group"]}}}}} \\')
            prev_g = r['group_idx']
        cells = [r['model']]
        for c, _hi in col_specs:
            mu = float(r[f'{c}_mean'])
            sd = float(r[f'{c}_sd'])
            is_best = abs(mu - best_vals[c]) < 1e-12
            cells.append(_fmt_pm(mu, sd, bold=is_best))
        body_lines.append(' & '.join(cells) + r' \\')

    # Compute exact self-referenced Stage-2 singles epi_beyond_rho delta for Mutate Everything caption note
    me_self_h, me_self_t = [], []
    for s in range(3):
        t_h = EPI_LIB.make_epi_table(sp, fr.preds['me2'][s], fr.preds['me2'][s], fr.preds['me2'][s], heads=('comb', 'add'), link=None)
        t_t = EPI_LIB.make_epi_table(sp, me_t_st2[s], me_t_st2[s], me_t_st2[s], heads=('comb', 'add'), link=None)
        me_self_h.append(float(EPI_LIB.compute_epi_metrics(t_h, head='comb', extended=True)['beyond_rho']))
        me_self_t.append(float(EPI_LIB.compute_epi_metrics(t_t, head='comb', extended=True)['beyond_rho']))
    me_self_h_mu, me_self_t_mu = float(np.mean(me_self_h)), float(np.mean(me_self_t))
    me_dep_h_mu = float(df.loc[df['model'] == 'Mutate Everything (Huber)', 'epi_beyond_rho_mean'].iloc[0])
    me_dep_t_mu = float(df.loc[df['model'] == 'Mutate Everything (Tobit)', 'epi_beyond_rho_mean'].iloc[0])

    tex = '\n'.join([
        r'\begin{table}[H]',
        r'\centering',
        (
            r'\caption{\textbf{Tobit NLL Retraining Ablation on Homology-Restricted MegaScale Test Doubles and Epistasis}. '
            r'Concise comparison of non-Tobit versus noisy-floor Tobit NLL retrained checkpoints ($\sigma_y=0.28$, $\mu_f=-0.14$, $\sigma_f=0.50$~kcal/mol; including range-tagged training rows) across all four canonical transfer-learning families (mean $\pm$ SD across $n=3$ independent training seeds). '
            r'For ESM-MSR, the naive MSE (no rank) ablation is shown alongside Tobit NLL alone (no rank) and full ESM-MSR (Tobit $+$ ListMLE) to separate Tobit NLL from ranking loss. '
            r'The SPURS-multi control uses the matching trained structural adapter (\texttt{legacy\_esm\_forward=false}); Mutate Everything (Stage~2) uses Stage-1 singles for $\widehat{\delta\Delta\Delta G}$ matching Table~\ref{tab:si_epistasis_hierarchy} '
            f'(self-referenced Stage-2 singles yield identical \\texttt{{epi\\_cell\\_mag}} and a similar Tobit \\texttt{{epi\\_beyond\\_rho}} shift: ${me_self_h_mu:.3f} \\to {me_self_t_mu:.3f}$ vs.\\ ${me_dep_h_mu:.3f} \\to {me_dep_t_mu:.3f}$). '
            r'Doubles $\rho$ and Doubles $\Delta\Delta G$ RMSE report 13-domain means across all $n=13{,}319$ test doubles (matching Table~\ref{tab:si_megascale_doubles}; within-domain $\rho$ is identical unlinked vs.\ linked except Mutate Everything Tobit, $0.677 \to 0.675$, due to floor ties; applying the Tobit link post-hoc to non-Tobit controls is shown for direct comparison). '
            r'Epistasis hierarchy metrics are evaluated strictly per domain on unlinked latent predictions (13-domain means; $n=12{,}455$ doubles with both singles measured; $n=7{,}405$ with $\Delta G_{\mathrm{add}}>0$): Floor-corr.\ $\rho$ (\texttt{epi\_beyond\_rho}) subtracts adaptive per-domain quantile-bin smoothers ($\le 15$ bins) on measured $\Delta G_{\mathrm{add}}$ and predicted $L_A+L_B$, and Mut.\ inter.\ (\texttt{epi\_cell\_mag}) double-centers unsmoothed latent $\delta\Delta\Delta G^\prime$ against per-domain floor-corrected measured residuals. '
            r'Per-domain mean RMSE is shown because a single large domain (\texttt{3DKM}, $n=4{,}342$, 32.6\% of doubles; ESM-MSR bias $+1.41$~kcal/mol under both MSE and Tobit) dominates pooled RMSE; pooled values are stored in the companion CSV. '
            r'Best mean per column is bolded.}'
        ),
        r'\label{tab:si_tobit_baselines_epistasis}',
        r'\footnotesize',
        r'\setlength{\tabcolsep}{4pt}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{@{}lcccccc@{}}',
        r'\toprule',
        r'{} & {} & \multicolumn{3}{c}{Epistasis (unlinked latent)} & \multicolumn{2}{c}{Doubles $\Delta\Delta G$ RMSE} \\',
        r'\cmidrule(lr){3-5} \cmidrule(lr){6-7}',
        r'Model & Doubles $\rho$ & Floor-corr.\ $\rho$ & Mut.\ inter.\ (all) & Mut.\ inter.\ ($\Delta G_{\mathrm{add}}>0$) & Unlinked & Tobit-linked \\',
        r'\midrule',
        *body_lines,
        r'\bottomrule',
        r'\end{tabular}',
        r'}',
        r'\end{table}',
        '',
    ])
    tex_path = TABLES_DIR / 'table_S3e_tobit_baselines_epistasis_hr.tex'
    atomic_write_text(tex_path, tex)
    print(f'Wrote {tex_path} and {csv_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
