#!/usr/bin/env python3
"""Build paired Supplementary Tables for Per-Domain Performance vs. Training-Set Similarity:
  1. table_S2f_hr_homology_trend.tex          (HR MegaScale test, n = 33 domains; backs fig:si_hr_test_homology_vs_perf)
  2. table_S2f_canonical_homology_trend.tex   (Canonical MegaScale test, n = 28 domains; backs fig:si_canonical_test_homology_vs_perf)

Enforces 6-group canonical model hierarchy with n=3 sub-table headers, mean +/- SD across seeds,
exact 4 ESMC-MSR combinations, published ThermoMPNN(-D) & SPURS(-multi) paired with canonical
retrains on the Canonical table (excluded on HR), '*' leak flags on externally leaked models,
and B = 1,000 joint domain x seed bootstrap CIs.

Outputs (under analysis/results/00_supplementary_figs/):
  - source_data/_hr_test_homology_trends_all_models.csv
  - source_data/_canonical_test_homology_trends_all_models.csv
  - tables/table_S2f_hr_homology_trend.tex
  - tables/table_S2f_canonical_homology_trend.tex
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_REPO_ROOT / 'src'),
    str(_REPO_ROOT / 'analysis'),
    str(_REPO_ROOT / 'analysis' / 'scripts'),
    str(_REPO_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis.data import load_frame
from msr_analysis.paths import (
    DATA_DIR,
    MSR_ROOT,
    REPO_ROOT,
    SUPPLEMENTARY_FIGS_DIR,
    atomic_to_csv,
    atomic_write_text,
    resolve_bench_family_dir,
)
import _si_table_conventions as C
from _mega_splits_data import add_mega_sigma05_to_frame
from _si_esm3_loaders import _extract_frame_preds_from_csv, load_model_on_frame
from build_canonical_test_homology_perf_figure import (
    _best_canonical_train_partners,
    _find_homology_pairs_csv,
    _joint_boot_trend,
)
from build_hr_test_homology_perf_figure import _best_train_partners as _best_hr_train_partners


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values preserving NaNs."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    q[ok] = out
    return q


def _dep_from_keys(fr, s_key: str, d_key: str, n_mut: np.ndarray) -> np.ndarray | None:
    if s_key not in fr.preds or d_key not in fr.preds:
        return None
    s = np.atleast_2d(np.asarray(fr.preds[s_key], dtype=float))
    d = np.atleast_2d(np.asarray(fr.preds[d_key], dtype=float))
    n_s = min(s.shape[0], d.shape[0])
    return np.where(n_mut[None, :] == 1, s[:n_s], d[:n_s])


def _load_canonical_esmc(fr, fam: str, sigma: str = '1.0') -> tuple[np.ndarray | None, int]:
    seeds = []
    for s in (1, 2, 3):
        p = resolve_bench_family_dir('mega_splits-test', fam, s) / f'best.ckpt_sigma{sigma}_unmasked_predictions.csv'
        if p.exists():
            d = _extract_frame_preds_from_csv(fr.spine, p, 'tsuboyama_mega_test')
            if d and 'dep' in d:
                seeds.append(d['dep'])
    if not seeds:
        return None, 0
    return np.stack(seeds, axis=0), len(seeds)


def _fmt_trend_p(p: float, q: float | None = None) -> str:
    if not np.isfinite(p):
        return C.MISSING_NA
    if p < 0.001:
        s = r'$<0.001$'
    elif p < 0.10:
        s = f'{p:.3f}'
    else:
        s = f'{p:.2f}'
    if p < 0.05:
        s = f'\\textit{{{s}}}'
    if q is not None and np.isfinite(q) and q < 0.05:
        s += r'$^\dagger$'
    return s


def _fmt_signed(v: float, prec: int = 3, italic: bool = False) -> str:
    if not np.isfinite(v):
        return C.MISSING_NA
    sgn = '+' if v >= 0 else '$-$'
    body = f'{sgn}{abs(v):.{prec}f}'
    return f'\\textit{{{body}}}' if italic else body


def _fmt_slope(v: float, lo: float, hi: float) -> str:
    def _s(x: float) -> str:
        return f'+{abs(x):.2f}' if x >= 0 else f'$-${abs(x):.2f}'
    return f'{_s(v)} [{_s(lo)}, {_s(hi)}]'


def _seed_sd(vals: np.ndarray) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if len(a) >= 2 else float('nan')


def _compute_records(
    *,
    fr,
    ds_key: str,
    doms: list[str],
    x_id: np.ndarray,
    x_tm: np.ndarray,
    is_nat: np.ndarray,
    is_hom: np.ndarray | None,
    specs: list[tuple[str, np.ndarray | None, str | None, tuple[int, int] | None]],
    B: int,
    canonical_megascale: bool,
    seed_offset: int = 100,
) -> pd.DataFrame:
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    grp = sp['group'].astype(str).to_numpy()
    x_grid_id = np.linspace(float(x_id.min()), float(x_id.max()), 10)
    x_grid_tm = np.linspace(float(x_tm.min()), float(x_tm.max()), 10)

    records = []
    for idx_m, (name, arr, loader_name, cov_badge) in enumerate(specs):
        if arr is None and loader_name is not None:
            res = load_model_on_frame(fr, ds_key, loader_name)
            arr = res.get('dep') if res else None
        if arr is None:
            continue
        arr = np.atleast_2d(np.asarray(arr, dtype=float))
        n_s = arr.shape[0]
        rho_mat = np.full((len(doms), n_s), np.nan, dtype=float)
        for di, dom in enumerate(doms):
            m = use & (grp == dom)
            for s in range(n_s):
                ok = m & np.isfinite(arr[s])
                if ok.sum() >= 3:
                    rho_mat[di, s] = float(spearmanr(y[ok], arr[s, ok]).statistic)
        per_dom = np.nanmean(rho_mat, axis=1)
        if not np.all(np.isfinite(per_dom)):
            continue
        per_seed_mean = np.nanmean(rho_mat, axis=0)

        st_id = _joint_boot_trend(x_id, rho_mat, x_grid_id, B=B, seed=seed_offset + idx_m * 2)
        st_tm = _joint_boot_trend(x_tm, rho_mat, x_grid_tm, B=B, seed=seed_offset + idx_m * 2 + 1)
        sp_nat_id = spearmanr(x_id[is_nat], per_dom[is_nat])
        sp_nat_tm = spearmanr(x_tm[is_nat], per_dom[is_nat])

        rec = {
            'model': name,
            'group': C.model_group(name),
            'leaked': C.is_leaked(name, ds_key, canonical_megascale=canonical_megascale),
            'n_seeds': n_s,
            'cov_k': cov_badge[0] if cov_badge else np.nan,
            'cov_n': cov_badge[1] if cov_badge else np.nan,
            'mean_rho': float(np.mean(per_seed_mean)),
            'mean_rho_sd': _seed_sd(per_seed_mean),
            'id_spearman_r': st_id['spearman_r'],
            'id_spearman_p': st_id['spearman_p'],
            'id_pearson_r': st_id['pearson_r'],
            'id_pearson_p': st_id['pearson_p'],
            'id_slope': st_id['slope'],
            'id_slope_lo': st_id['slope_lo'],
            'id_slope_hi': st_id['slope_hi'],
            'tm_spearman_r': st_tm['spearman_r'],
            'tm_spearman_p': st_tm['spearman_p'],
            'tm_pearson_r': st_tm['pearson_r'],
            'tm_pearson_p': st_tm['pearson_p'],
            'tm_slope': st_tm['slope'],
            'tm_slope_lo': st_tm['slope_lo'],
            'tm_slope_hi': st_tm['slope_hi'],
            'nat_id_spearman_r': float(sp_nat_id.statistic),
            'nat_id_spearman_p': float(sp_nat_id.pvalue),
            'nat_tm_spearman_r': float(sp_nat_tm.statistic),
            'nat_tm_spearman_p': float(sp_nat_tm.pvalue),
            'B': B,
        }
        if is_hom is not None:
            rho_hom = float(np.mean(per_dom[is_hom]))
            rho_clean = float(np.mean(per_dom[~is_hom]))
            mw_p = float(mannwhitneyu(per_dom[is_hom], per_dom[~is_hom], alternative='two-sided').pvalue)
            rec.update({
                'rho_hom_16': rho_hom,
                'rho_clean_12': rho_clean,
                'delta_hom_clean': rho_hom - rho_clean,
                'hom_vs_clean_mw_p': mw_p,
            })
        records.append(rec)

    df = pd.DataFrame(records)
    # Sort strictly by canonical 6-group ordering
    df['_sort'] = [C.canonical_sort_key(m) for m in df['model']]
    df = df.sort_values('_sort').drop(columns=['_sort']).reset_index(drop=True)
    df['id_spearman_q'] = _bh_fdr(df['id_spearman_p'].to_numpy())
    df['tm_spearman_q'] = _bh_fdr(df['tm_spearman_p'].to_numpy())
    df['nat_id_spearman_q'] = _bh_fdr(df['nat_id_spearman_p'].to_numpy())
    if is_hom is not None:
        df['hom_vs_clean_mw_q'] = _bh_fdr(df['hom_vs_clean_mw_p'].to_numpy())
    return df


def _render_trend_tex(
    df: pd.DataFrame,
    *,
    is_canonical: bool,
    B: int,
    n_doms: int,
    n_nat: int,
    out_tex: Path,
) -> Path:
    has_hom = is_canonical
    n_cols = 12 if has_hom else 10
    rows_dicts = df.to_dict(orient='records')
    bold_rho = C.bold_best_clean(rows_dicts, 'mean_rho', higher_is_better=True, decimals=3)

    has_6b_partial = any(
        str(r['model']).startswith('ESMC-6B-MSR') and pd.notna(r.get('cov_k')) and int(r['cov_k']) < 3
        for r in rows_dicts
    )
    body_rows: list[str] = []
    prev_grp = None
    for i, r in enumerate(rows_dicts):
        cov = (int(r['cov_k']), int(r['cov_n'])) if pd.notna(r['cov_k']) else None
        disp = C.standardize_model_name(r['model'], leaked=bool(r['leaked']), cov_badge=cov)
        cells = [
            disp,
            C.fmt_val_sd(r['mean_rho'], r['mean_rho_sd'], digits=3, bold=(i in bold_rho)),
            _fmt_signed(r['id_spearman_r'], 3, italic=(r['id_spearman_p'] < 0.05)),
            _fmt_trend_p(r['id_spearman_p'], r['id_spearman_q']),
            _fmt_slope(r['id_slope'], r['id_slope_lo'], r['id_slope_hi']),
            _fmt_signed(r['tm_spearman_r'], 3, italic=(r['tm_spearman_p'] < 0.05)),
            _fmt_trend_p(r['tm_spearman_p'], r['tm_spearman_q']),
            _fmt_slope(r['tm_slope'], r['tm_slope_lo'], r['tm_slope_hi']),
            _fmt_signed(r['nat_id_spearman_r'], 3, italic=(r['nat_id_spearman_p'] < 0.05)),
            _fmt_trend_p(r['nat_id_spearman_p'], r['nat_id_spearman_q']),
        ]
        if has_hom:
            cells.extend([
                _fmt_signed(r['delta_hom_clean'], 3, italic=(r['hom_vs_clean_mw_p'] < 0.05)),
                _fmt_trend_p(r['hom_vs_clean_mw_p'], r['hom_vs_clean_mw_q']),
            ])
        prev_grp = C.append_grouped_row(
            body_rows, prev_grp, r['model'], ' & '.join(cells) + r' \\',
            n_cols=n_cols, canonical=is_canonical, has_6b_2of3=has_6b_partial,
        )

    b_tex = f'{B:,}'.replace(',', '{,}')
    if is_canonical:
        col_spec = 'l' + 'c' * (n_cols - 1)
        header_lines = [
            rf'{{}} & {{}} & \multicolumn{{3}}{{c}}{{Max Seq.\ Identity ($n={n_doms}$)}} & \multicolumn{{3}}{{c}}{{Max TM-Score ($n={n_doms}$)}} & \multicolumn{{2}}{{c}}{{Natural Seq.\ ID ($n={n_nat}$)}} & \multicolumn{{2}}{{c}}{{Hom.\ (16) vs.\ Clean (12)}} \\',
            r'\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-10} \cmidrule(lr){11-12}',
            r'Model & Mean $\rho$ & $r_s$ & $p$ & Slope [95\% CI] & $r_s$ & $p$ & Slope [95\% CI] & $r_s$ & $p$ & $\Delta\rho$ & $p_{\text{MW}}$ \\',
        ]
        title = rf'Per-Domain Performance vs.\ Training-Set Similarity on Canonical MegaScale Test ($n = {n_doms}$ Domains)'
        scope = (
            rf"All-model audit of whether per-domain Spearman's $\rho$ on the {n_doms} Canonical MegaScale (\texttt{{mega\_splits}}) test domains "
            rf'({n_nat} natural, {n_doms - n_nat} \textit{{de novo}}; 49,048 uncensored variants; supporting Supplementary Fig.~\ref{{fig:si_canonical_test_homology_vs_perf}}) correlates with maximum BLOSUM62 local sequence identity '
            r'(0.209--0.750; 7/28 $>0.40$) or Foldseek shorter-chain TM-score (0.401--0.906; 15/28 $>0.70$) to the 239 Canonical training domains.'
        )
        boot_note = (
            rf'Left/middle blocks report Spearman $r_s$, two-sided $p$, and OLS slope with 95\% joint domain $\times$ seed bootstrap CI ($B={b_tex}$); '
            r'right blocks restrict to natural domains and compare the 16 homologous vs.\ 12 homology-clean domains (two-sided Mann--Whitney $U$). '
            r'Uncorrected $p<0.05$ trend statistics are italicized; $^\dagger$ marks Benjamini--Hochberg FDR $q<0.05$ within each column.'
        )
        label = 'tab:si_megasplits_homology_trend'
    else:
        col_spec = 'l' + 'c' * (n_cols - 1)
        header_lines = [
            rf'{{}} & {{}} & \multicolumn{{3}}{{c}}{{Max Seq.\ Identity ($n={n_doms}$)}} & \multicolumn{{3}}{{c}}{{Max TM-Score ($n={n_doms}$)}} & \multicolumn{{2}}{{c}}{{Natural Seq.\ ID ($n={n_nat}$)}} \\',
            r'\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-10}',
            r'Model & Mean $\rho$ & $r_s$ & $p$ & Slope [95\% CI] & $r_s$ & $p$ & Slope [95\% CI] & $r_s$ & $p$ \\',
        ]
        title = rf'Per-Domain Performance vs.\ Training-Set Similarity on Homology-Restricted MegaScale Test ($n = {n_doms}$ Domains)'
        scope = (
            rf"All-model audit of whether per-domain Spearman's $\rho$ on the {n_doms} Homology-Restricted MegaScale test domains "
            rf'({n_nat} natural, {n_doms - n_nat} \textit{{de novo}}; 48,740 uncensored variants; supporting Supplementary Fig.~\ref{{fig:si_hr_test_homology_vs_perf}}) correlates with maximum BLOSUM62 '
            r'local sequence identity ($\le 0.40$) or Foldseek shorter-chain TM-score ($\le 0.70$) to the 172 Homology-Restricted training domains (0/33 homologous by construction).'
        )
        boot_note = (
            rf'Left/middle blocks report Spearman $r_s$, two-sided $p$, and OLS slope with 95\% joint domain $\times$ seed bootstrap CI ($B={b_tex}$); '
            r'right block restricts to natural PDB domains. Uncorrected $p<0.05$ trend statistics are italicized; $^\dagger$ marks Benjamini--Hochberg FDR $q<0.05$ within each column.'
        )
        label = 'tab:si_hr_homology_trend'

    hr_metrics = r'Values report mean $\pm$ SD across independent training seeds ($n=3$ for transfer-learned models; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).'
    can_metrics = r'Values report mean $\pm$ SD across independent training seeds ($n=3$ for transfer-learned models and published ThermoMPNN ensemble; published SPURS $n=1$; $n=3$ replicates for ProteinMPNN and Rosetta; single runs otherwise).'
    caption_body = C.build_standard_caption(
        scope,
        metrics_note=(can_metrics if is_canonical else hr_metrics),
        bootstrap_note=boot_note,
        leak_note=r'Best clean Mean $\rho$ is bolded; externally leaked models ($\ge 0.5\%$ training overlap, Tables~\ref{tab:si_leakage_audit_main}--\ref{tab:si_leakage_audit_supp}) are marked $^*$ and excluded from bolding.',
        missing_note=(r'Orange \textsuperscript{\textcolor{orange!85!black}{\textbf{2/3}}} denotes partial seed coverage where present.' if (is_canonical and has_6b_partial) else None),
    )
    tex = C.render_table(
        caption_title=title,
        caption_body=caption_body,
        label=label,
        col_spec=col_spec,
        header_lines=header_lines,
        body_rows=body_rows,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3.5pt',
    )
    atomic_write_text(out_tex, tex)
    print(f'Wrote {out_tex} ({len(df)} models, B={B})', flush=True)
    return out_tex


def build_both_tables(B: int = 1000) -> tuple[Path, Path]:
    pairs = pd.read_csv(_find_homology_pairs_csv())
    la_path = REPO_ROOT / 'data/splits_oct06_capped_library_assignment.csv'
    if not la_path.exists():
        la_path = DATA_DIR / 'splits_oct06_capped_library_assignment.csv'
    la = pd.read_csv(la_path)
    nat_map = dict(zip(la['code_wt'], la['natural'].astype(bool)))

    src_dir = SUPPLEMENTARY_FIGS_DIR / 'source_data'
    tab_dir = SUPPLEMENTARY_FIGS_DIR / 'tables'
    src_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Homology-Restricted MegaScale Test (n = 33 domains) ----
    hr_pkl = REPO_ROOT / 'data/splits_oct06_capped.pkl'
    if not hr_pkl.exists():
        hr_pkl = DATA_DIR / 'splits_oct06_capped.pkl'
    hom_hr = _best_hr_train_partners(pairs, hr_pkl).set_index('domain')
    fr_hr = load_frame('tsuboyama_capped_test', include_overlapped_esm3dg=True)
    n_mut_hr = fr_hr.spine['n_mut'].to_numpy(int)
    doms_hr = sorted(hom_hr.index)
    is_nat_hr = np.array([nat_map[d] for d in doms_hr], dtype=bool)

    hr_specs = [
        ('ESM-MSR', _dep_from_keys(fr_hr, 'msrp0:wt', 'msrp0:comb', n_mut_hr), None, None),
        ('ESM-MSR (Dual-view always)', np.atleast_2d(fr_hr.preds['msrp0:comb']), None, None),
        ('ESM-MSR (WT-view only)', np.atleast_2d(fr_hr.preds['msrp0:wt']), None, None),
        ('ESM-MSR (indep. mask.)', None, 'ESM-MSR (indep. mask.)', None),
        ('ESM-MSR σ=0.5', _dep_from_keys(fr_hr, 'msrp0@0.5:wt', 'msrp0@0.5:comb', n_mut_hr), None, None),
        ('ESMC-600M-MSR', None, 'ESMC-600M-MSR', None),
        ('ESMC-600M-MSR σ=0.5', None, 'ESMC-600M-MSR σ=0.5', None),
        ('ESMC-6B-MSR', None, 'ESMC-6B-MSR', None),
        ('ESMC-6B-MSR σ=0.5', None, 'ESMC-6B-MSR σ=0.5', None),
        ('ESM3-small-open', None, 'ESM3-small-open', None),
        ('ESM3-small', None, 'ESM3-small', None),
        ('ESM3-medium', None, 'ESM3-medium', None),
        ('ESM3-large', None, 'ESM3-large', None),
        ('ESMC-600M', None, 'ESMC-600M', None),
        ('ESMC-6B', None, 'ESMC-6B', None),
        ('ProteinMPNN', _dep_from_keys(fr_hr, 'pmpnn', 'pmpnn', n_mut_hr), None, None),
        ('ProSST', _dep_from_keys(fr_hr, 'prosst', 'prosst', n_mut_hr), None, None),
        ('Mutate Everything', _dep_from_keys(fr_hr, 'me1', 'me2', n_mut_hr), None, None),
        ('ThermoMPNN', _dep_from_keys(fr_hr, 'tmpnn', 'tmpnnd', n_mut_hr), None, None),
        ('SPURS', _dep_from_keys(fr_hr, 'spurs', 'spursm', n_mut_hr), None, None),
        ('UniStab', _dep_from_keys(fr_hr, 'unistab', 'unistab', n_mut_hr), None, None),
        ('GeoDDG-3D', _dep_from_keys(fr_hr, 'geoddg', 'geoddg', n_mut_hr), None, None),
        ('ESM3ΔG', _dep_from_keys(fr_hr, 'esm3dg', 'esm3dg', n_mut_hr), None, None),
        ('Rosetta', _dep_from_keys(fr_hr, 'rosetta', 'rosetta', n_mut_hr), None, None),
        ('DDGemb', _dep_from_keys(fr_hr, 'ddgemb', 'ddgemb', n_mut_hr), None, None),
        ('ESMtherm', _dep_from_keys(fr_hr, 'esmtherm', 'esmtherm', n_mut_hr), None, None),
        ('IFUM (WT backbone)', _dep_from_keys(fr_hr, 'ifum_wt', 'ifum_wt', n_mut_hr), None, None),
        ('IFUM (ESMFold)', _dep_from_keys(fr_hr, 'ifum_esmfold', 'ifum_esmfold', n_mut_hr), None, None),
    ]
    df_hr = _compute_records(
        fr=fr_hr, ds_key='tsuboyama_capped_test', doms=doms_hr,
        x_id=hom_hr.loc[doms_hr, 'max_identity'].to_numpy(float),
        x_tm=hom_hr.loc[doms_hr, 'max_tm'].to_numpy(float),
        is_nat=is_nat_hr, is_hom=None, specs=hr_specs, B=B, canonical_megascale=False, seed_offset=500,
    )
    atomic_to_csv(df_hr, src_dir / '_hr_test_homology_trends_all_models.csv', index=False)
    out_hr = _render_trend_tex(
        df_hr, is_canonical=False, B=B, n_doms=len(doms_hr), n_nat=int(is_nat_hr.sum()),
        out_tex=tab_dir / 'table_S2f_hr_homology_trend.tex',
    )

    # ---- 2. Canonical MegaScale Test (n = 28 domains) ----
    mega_pkl = REPO_ROOT / 'data/mega_splits.pkl'
    if not mega_pkl.exists():
        mega_pkl = DATA_DIR / 'mega_splits.pkl'
    hom_can = _best_canonical_train_partners(pairs, mega_pkl).set_index('domain')
    fr_can = load_frame('tsuboyama_mega_test', include_overlapped_esm3dg=True)
    fr_can = add_mega_sigma05_to_frame('tsuboyama_mega_test', fr_can)
    n_mut_can = fr_can.spine['n_mut'].to_numpy(int)
    doms_can = sorted(hom_can.index)
    is_nat_can = np.array([nat_map[d] for d in doms_can], dtype=bool)
    is_hom_can = hom_can.loc[doms_can, 'homologous_4part'].to_numpy(bool)

    esmc600_arr, esmc600_ns = _load_canonical_esmc(fr_can, 'FINAL_p0_mega_esmc600m', '1.0')
    esmc600_s05_arr, esmc600_s05_ns = _load_canonical_esmc(fr_can, 'FINAL_p0_mega_esmc600m', '0.5')
    esmc6b_arr, esmc6b_ns = _load_canonical_esmc(fr_can, 'FINAL_p0_mega_esmc6b', '1.0')
    esmc6b_s05_arr, esmc6b_s05_ns = _load_canonical_esmc(fr_can, 'FINAL_p0_mega_esmc6b', '0.5')

    can_specs = [
        ('ESM-MSR', _dep_from_keys(fr_can, 'msrp0:wt', 'msrp0:comb', n_mut_can), None, None),
        ('ESM-MSR (Dual-view always)', np.atleast_2d(fr_can.preds['msrp0:comb']), None, None),
        ('ESM-MSR (WT-view only)', np.atleast_2d(fr_can.preds['msrp0:wt']), None, None),
        ('ESM-MSR σ=0.5', _dep_from_keys(fr_can, 'msrp0@0.5:wt', 'msrp0@0.5:comb', n_mut_can), None, None),
        ('ESMC-600M-MSR', esmc600_arr, None, (esmc600_ns, 3) if 0 < esmc600_ns < 3 else None),
        ('ESMC-600M-MSR σ=0.5', esmc600_s05_arr, None, (esmc600_s05_ns, 3) if 0 < esmc600_s05_ns < 3 else None),
        ('ESMC-6B-MSR', esmc6b_arr, None, (esmc6b_ns, 3) if 0 < esmc6b_ns < 3 else None),
        ('ESMC-6B-MSR σ=0.5', esmc6b_s05_arr, None, (esmc6b_s05_ns, 3) if 0 < esmc6b_s05_ns < 3 else None),
        ('ESM3-small-open', None, 'ESM3-small-open', None),
        ('ESM3-small', None, 'ESM3-small', None),
        ('ESM3-medium', None, 'ESM3-medium', None),
        ('ESM3-large', None, 'ESM3-large', None),
        ('ESMC-600M', None, 'ESMC-600M', None),
        ('ESMC-6B', None, 'ESMC-6B', None),
        ('ProteinMPNN', _dep_from_keys(fr_can, 'pmpnn', 'pmpnn', n_mut_can), None, None),
        ('ProSST', _dep_from_keys(fr_can, 'prosst', 'prosst', n_mut_can), None, None),
        ('Mutate Everything', _dep_from_keys(fr_can, 'me1', 'me2', n_mut_can), None, None),
        ('ThermoMPNN', _dep_from_keys(fr_can, 'tmpnn', 'tmpnnd', n_mut_can), None, None),
        ('ThermoMPNN (published)', _dep_from_keys(fr_can, 'tmpnnpub', 'tmpnndpub', n_mut_can), None, None),
        ('SPURS', _dep_from_keys(fr_can, 'spurs', 'spursm', n_mut_can), None, None),
        ('SPURS (published)', _dep_from_keys(fr_can, 'spurspub', 'spurspubm', n_mut_can), None, None),
        ('UniStab', _dep_from_keys(fr_can, 'unistab', 'unistab', n_mut_can), None, None),
        ('GeoDDG-3D', _dep_from_keys(fr_can, 'geoddg', 'geoddg', n_mut_can), None, None),
        ('ESM3ΔG', _dep_from_keys(fr_can, 'esm3dg', 'esm3dg', n_mut_can), None, None),
        ('Rosetta', _dep_from_keys(fr_can, 'rosetta', 'rosetta', n_mut_can), None, None),
        ('ESMtherm', _dep_from_keys(fr_can, 'esmtherm', 'esmtherm', n_mut_can), None, None),
        ('IFUM (WT backbone)', _dep_from_keys(fr_can, 'ifum_wt', 'ifum_wt', n_mut_can), None, None),
        ('IFUM (ESMFold)', _dep_from_keys(fr_can, 'ifum_esmfold', 'ifum_esmfold', n_mut_can), None, None),
    ]
    df_can = _compute_records(
        fr=fr_can, ds_key='tsuboyama_mega_test', doms=doms_can,
        x_id=hom_can.loc[doms_can, 'max_identity'].to_numpy(float),
        x_tm=hom_can.loc[doms_can, 'max_tm'].to_numpy(float),
        is_nat=is_nat_can, is_hom=is_hom_can, specs=can_specs, B=B, canonical_megascale=True, seed_offset=100,
    )
    atomic_to_csv(df_can, src_dir / '_canonical_test_homology_trends_all_models.csv', index=False)
    out_can = _render_trend_tex(
        df_can, is_canonical=True, B=B, n_doms=len(doms_can), n_nat=int(is_nat_can.sum()),
        out_tex=tab_dir / 'table_S2f_canonical_homology_trend.tex',
    )
    return out_hr, out_can


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (default 1000)')
    args = ap.parse_args()
    build_both_tables(B=args.B)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
