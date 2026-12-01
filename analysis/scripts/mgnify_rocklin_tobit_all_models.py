#!/usr/bin/env python3
"""Compare applying the Tobit observation link h(dG_wt + ddG_hat) - dG_wt across ALL models
on 4-part held-out MGnify and Rocklin de novo designs.

Outputs (under results/05_mgnify/):
  - mgnify_rocklin_tobit_all_models.{png,pdf}
  - mgnify_rocklin_tobit_all_models.csv
  - annotations/mgnify_rocklin_tobit_all_models.txt
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import pearsonr

_SCRIPT_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msr_analysis import models as M
from msr_analysis import style
from msr_analysis.paths import ESM3_ZS_CATALOG_CAL, atomic_to_csv, atomic_write_text, results_dir
from msr_analysis.tobit import TOBIT, linked
from pipelines.p04_mgnify_rocklin import (
    MIN_VARIANTS,
    _FastPooledRank,
    _eval_pooled_fast,
    _prepare_heldout_models,
    _scaffold_rho_per_seed,
)

# Models whose predictions are on kcal/mol ddG scale (plus uncalibrated zero-shot shown in Spearman panel)
UNCAL_ZEROSHOT = {'ProSST', 'ProteinMPNN'}
MODEL_ORDER = [
    'ProSST',
    'ProteinMPNN',
    'ESM3-small-open',
    'ESM-MSR σ=0.5',
    'ESM-MSR',
    'MutateEverything',
    'ThermoMPNN',
    'SPURS',
    'GeoDDG-3D',
    'Rosetta',
    'ESM3ΔG',
]
SHORT_LABEL = {
    'ProSST': 'ProSST*',
    'ProteinMPNN': 'ProteinMPNN*',
    'ESM3-small-open': 'ESM3-small-open\n(σ=0, cal.)',
    'ESM-MSR σ=0.5': 'ESM-MSR\nσ=0.5',
    'ESM-MSR': 'ESM-MSR',
    'MutateEverything': 'Mutate-\nEverything',
    'ThermoMPNN': 'Thermo-\nMPNN-D',
    'SPURS': 'SPURS-\nmulti',
    'GeoDDG-3D': 'GeoDDG-3D',
    'Rosetta': 'Rosetta',
    'ESM3ΔG': 'ESM3ΔG†',
}


def _load_esm3_cal_mgnify(ids: np.ndarray) -> np.ndarray | None:
    f = ESM3_ZS_CATALOG_CAL / 'unmasked' / 'mgnify' / 'predictions.csv.gz'
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=['uid', 'wt_lora_pred'], low_memory=False)
    return d.drop_duplicates('uid').set_index('uid')['wt_lora_pred'].reindex(ids).to_numpy(float)


def _rmse_boot(preds_list: list[np.ndarray], y: np.ndarray, code: np.ndarray, scaf_counts: np.ndarray | None, seed_w: np.ndarray, mut_seed: int = 19) -> tuple[float, float, float]:
    n = len(y)
    n_seeds = len(preds_list)
    B = len(seed_w)
    sq_err = np.vstack([(p - y) ** 2 for p in preds_list])  # (n_seeds, n)
    pt = float(np.mean(np.sqrt(sq_err.mean(axis=1))))
    if n_seeds > 1 and seed_w.shape[1] != n_seeds:
        sw = np.random.default_rng(701).multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=B).astype(np.float64) / n_seeds
    else:
        sw = seed_w
    reps = np.empty(B, dtype=np.float64)
    for bi in range(B):
        w = np.bincount(
            np.random.default_rng([mut_seed, bi]).integers(0, n, size=n),
            minlength=n,
        ).astype(np.float64)
        per_s = np.sqrt((sq_err @ w) / n)
        reps[bi] = float(np.dot(sw[bi], per_s)) if n_seeds > 1 else float(per_s[0])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return pt, float(lo), float(hi)


def main(B: int = 100, workers: int = 8) -> None:
    out_dir = results_dir('mgnify')
    supp_dir = results_dir('supplementary_figs')
    ann_dir = supp_dir / 'annotations'
    src_dir = supp_dir / 'source_data'
    ann_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    sets_cfg = {
        'MGnify': dict(run='all', src='mgnify'),
        'Rocklin designs': dict(run='rdenovo', src='rocklin_denovo'),
    }

    rows = []
    floor_baselines: dict[str, dict[str, float]] = {}

    for ds_name, cfg in sets_cfg.items():
        print(f'[tobit_all_models] Loading held-out {ds_name}...', flush=True)
        d, preds = _prepare_heldout_models(cfg)
        # Ensure ESM3-small-open uses pLDDT=1 cal file if true-ZS mgnify not yet written
        e3_cal = _load_esm3_cal_mgnify(d['id'].to_numpy())
        if e3_cal is not None and np.isfinite(e3_cal).any():
            preds['ESM3-small-open'] = ('WT head (sigma 0, cal.)', [e3_cal], [e3_cal])
        # Harmonize ESM3dG -> ESM3ΔG display name
        if 'ESM3dG' in preds:
            preds['ESM3ΔG'] = preds.pop('ESM3dG')

        y = d['y'].to_numpy(float)
        dg_wt = d['dG_wt'].to_numpy(float)
        code, uniq = pd.factorize(d['code_wt'])
        code = code.astype(np.int32)
        n_scaf = len(uniq)
        cnt = np.bincount(code, minlength=n_scaf)
        big = cnt >= MIN_VARIANTS

        rng = np.random.default_rng(19)
        scaf_counts = rng.multinomial(n_scaf, np.full(n_scaf, 1.0 / n_scaf), size=B).astype(float)
        seed_w = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B).astype(float) / 3.0

        # Null dG_wt-only floor baseline: constant latent ddG = mean(y) passed through Tobit link
        const_lat = np.full_like(y, float(np.nanmean(y)))
        null_linked = linked(const_lat, dg_wt, **TOBIT)
        ry_all = _FastPooledRank(y, need_inv=True)
        pt_null, _ = _eval_pooled_fast({'null': [_FastPooledRank(null_linked)]}, ry_all, len(y), code, scaf_counts[:0], seed_w[:0], workers=1)
        rmse_null = float(np.sqrt(np.mean((null_linked - y) ** 2)))
        floor_baselines[ds_name] = {'rho': float(pt_null['null'][0]), 'rmse': rmse_null}
        print(f'  [{ds_name}] n={len(y):,} ({n_scaf:,} scaffolds) | dG_wt-only floor null: pooled rho={pt_null["null"][0]:.4f}, RMSE={rmse_null:.3f}', flush=True)

        # Evaluate every model in canonical order: raw (unlinked) AND Tobit-linked
        for mn in MODEL_ORDER:
            if mn not in preds:
                continue
            _, P_raw, _ = preds[mn]
            ok = np.isfinite(y) & np.isfinite(dg_wt) & np.all([np.isfinite(p) for p in P_raw], axis=0)
            if ok.mean() < 0.05:
                continue
            idx = np.flatnonzero(ok)
            y_m = y[idx]
            dg_m = dg_wt[idx]
            c_m, u_m = pd.factorize(d['code_wt'].to_numpy()[idx])
            c_m = c_m.astype(np.int32)
            n_u = len(u_m)
            if ok.all():
                sc_m = scaf_counts
                ry_m = ry_all
            else:
                sc_m = np.random.default_rng(19).multinomial(n_u, np.full(n_u, 1.0 / n_u), size=B).astype(float)
                ry_m = _FastPooledRank(y_m, need_inv=True)

            P_lat = [p[idx] for p in P_raw]
            P_lnk = [linked(p, dg_m, **TOBIT) for p in P_lat]

            xr_dict = {
                'raw': [_FastPooledRank(p) for p in P_lat],
                'linked': [_FastPooledRank(p) for p in P_lnk],
            }
            pt_map, reps_map = _eval_pooled_fast(xr_dict, ry_m, len(y_m), c_m, sc_m, seed_w, workers=workers)

            # Per-scaffold mean rho (monotone within scaffold -> identical for raw & linked)
            c_big_cnt = np.bincount(c_m, minlength=n_u)
            big_m = c_big_cnt >= MIN_VARIANTS
            ps_vals = [float(np.nanmean(_scaffold_rho_per_seed(c_m.astype(np.int64), n_u, p, y_m)[big_m])) for p in P_lat]
            ps_rho = float(np.mean(ps_vals))

            for form, P_use, k_key in (('raw', P_lat, 'raw'), ('tobit_linked', P_lnk, 'linked')):
                rho_pt = float(pt_map[k_key][0])
                rho_lo, rho_hi = map(float, np.nanpercentile(reps_map[k_key], [2.5, 97.5]))
                r_pt = float(np.mean([pearsonr(p, y_m)[0] for p in P_use]))
                rmse_pt, rmse_lo, rmse_hi = _rmse_boot(P_use, y_m, c_m, sc_m, seed_w)
                rows.append(dict(
                    dataset=ds_name, model=mn, form=form,
                    kcal_scale=(mn not in UNCAL_ZEROSHOT),
                    n_variants=int(len(y_m)), n_scaffolds=int(n_u), coverage=float(ok.mean()),
                    pooled_rho=rho_pt, rho_lo=rho_lo, rho_hi=rho_hi,
                    per_scaffold_rho=ps_rho,
                    pearson_r=r_pt,
                    rmse=rmse_pt, rmse_lo=rmse_lo, rmse_hi=rmse_hi,
                ))
            d_reps = reps_map['linked'] - reps_map['raw']
            d_pt = float(pt_map['linked'][0] - pt_map['raw'][0])
            print(
                f'  [{ds_name:15s}] {mn:18s}: pooled rho {pt_map["raw"][0]:.3f} -> {pt_map["linked"][0]:.3f} ({d_pt:+.3f}) | '
                f'RMSE {rows[-2]["rmse"]:.3f} -> {rows[-1]["rmse"]:.3f} ({rows[-1]["rmse"]-rows[-2]["rmse"]:+.3f}) | '
                f'per-scaf {ps_rho:.3f} (cov={ok.mean():.1%})',
                flush=True,
            )

    df_res = pd.DataFrame(rows)
    atomic_to_csv(df_res, out_dir / 'mgnify_rocklin_tobit_all_models.csv', index=False, float_format='%.4f')
    atomic_to_csv(df_res, src_dir / '_mgnify_rocklin_tobit_all_models_sourcedata.csv', index=False, float_format='%.4f')

    # --- Build clean 2x2 comparison figure (no embedded title or bottom caption) ---
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6), facecolor='white')
    datasets = ['MGnify', 'Rocklin designs']
    panel_letters = [['a', 'b'], ['c', 'd']]

    for row_i, ds_name in enumerate(datasets):
        sub_ds = df_res[df_res['dataset'] == ds_name]
        models_rho = [m for m in MODEL_ORDER if m in set(sub_ds['model'])]
        models_rmse = [m for m in models_rho if m not in UNCAL_ZEROSHOT]

        # Left column: Pooled Spearman rho (raw vs Tobit-linked)
        ax_r = axes[row_i, 0]
        xs = np.arange(len(models_rho))
        w = 0.36
        for i, mn in enumerate(models_rho):
            col = M.color(mn)
            r_raw = sub_ds[(sub_ds['model'] == mn) & (sub_ds['form'] == 'raw')].iloc[0]
            r_lnk = sub_ds[(sub_ds['model'] == mn) & (sub_ds['form'] == 'tobit_linked')].iloc[0]
            ax_r.bar(
                xs[i] - w / 2, r_raw['pooled_rho'], width=w,
                color=col, alpha=0.38, edgecolor=col, lw=1.2, hatch='///', zorder=3,
            )
            ax_r.errorbar(
                xs[i] - w / 2, r_raw['pooled_rho'],
                yerr=[[max(0.0, r_raw['pooled_rho'] - r_raw['rho_lo'])], [max(0.0, r_raw['rho_hi'] - r_raw['pooled_rho'])]],
                fmt='none', ecolor='#b03a2e', elinewidth=1.1, capsize=2.5, zorder=5,
            )
            ax_r.bar(
                xs[i] + w / 2, r_lnk['pooled_rho'], width=w,
                color=col, alpha=0.92, edgecolor='#222222', lw=1.0, zorder=3,
            )
            ax_r.errorbar(
                xs[i] + w / 2, r_lnk['pooled_rho'],
                yerr=[[max(0.0, r_lnk['pooled_rho'] - r_lnk['rho_lo'])], [max(0.0, r_lnk['rho_hi'] - r_lnk['pooled_rho'])]],
                fmt='none', ecolor='#b03a2e', elinewidth=1.1, capsize=2.5, zorder=5,
            )
            ax_r.text(xs[i] - w / 2, max(r_raw['rho_hi'], r_raw['pooled_rho']) + 0.014, f"{r_raw['pooled_rho']:.2f}", ha='center', va='bottom', fontsize=7.6, color='#444444', rotation=90)
            ax_r.text(xs[i] + w / 2, max(r_lnk['rho_hi'], r_lnk['pooled_rho']) + 0.014, f"{r_lnk['pooled_rho']:.2f}", ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#111111', rotation=90)

        null_rho = floor_baselines[ds_name]['rho']
        ax_r.axhline(null_rho, color='#555555', ls='--', lw=1.2, zorder=6)
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels([SHORT_LABEL.get(m, m) for m in models_rho], fontsize=8.3, rotation=24, ha='right')
        ax_r.set_ylabel(f"{ds_name}\nPooled Spearman ρ", fontsize=10.2)
        ax_r.set_ylim(0.0, 0.90 if ds_name == 'MGnify' else 0.72)
        ax_r.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax_r.spines['top'].set_visible(False)
        ax_r.spines['right'].set_visible(False)
        if row_i == 0:
            ax_r.legend(
                handles=[
                    Patch(fc='#888888', alpha=0.38, ec='#555555', hatch='///', label='Raw / unlinked'),
                    Patch(fc='#555555', alpha=0.92, ec='#222222', label='Tobit-linked: h(ΔG_wt + ΔΔĜ) − ΔG_wt'),
                    Line2D([0], [0], color='#555555', ls='--', lw=1.2, label=f'ΔG_wt-only floor ({null_rho:.2f})'),
                ],
                loc='upper left', fontsize=8.0, frameon=True, framealpha=0.94, edgecolor='#dddddd',
            )
        else:
            ax_r.legend(
                handles=[Line2D([0], [0], color='#555555', ls='--', lw=1.2, label=f'ΔG_wt-only floor ({null_rho:.2f})')],
                loc='upper left', fontsize=8.0, frameon=True, framealpha=0.94, edgecolor='#dddddd',
            )

        # Right column: Pooled RMSE (kcal/mol models only)
        ax_e = axes[row_i, 1]
        xe = np.arange(len(models_rmse))
        ymax_e = 0.0
        for i, mn in enumerate(models_rmse):
            col = M.color(mn)
            r_raw = sub_ds[(sub_ds['model'] == mn) & (sub_ds['form'] == 'raw')].iloc[0]
            r_lnk = sub_ds[(sub_ds['model'] == mn) & (sub_ds['form'] == 'tobit_linked')].iloc[0]
            ax_e.bar(
                xe[i] - w / 2, r_raw['rmse'], width=w,
                color=col, alpha=0.38, edgecolor=col, lw=1.2, hatch='///', zorder=3,
            )
            ax_e.errorbar(
                xe[i] - w / 2, r_raw['rmse'],
                yerr=[[max(0.0, r_raw['rmse'] - r_raw['rmse_lo'])], [max(0.0, r_raw['rmse_hi'] - r_raw['rmse'])]],
                fmt='none', ecolor='#b03a2e', elinewidth=1.1, capsize=2.5, zorder=5,
            )
            ax_e.bar(
                xe[i] + w / 2, r_lnk['rmse'], width=w,
                color=col, alpha=0.92, edgecolor='#222222', lw=1.0, zorder=3,
            )
            ax_e.errorbar(
                xe[i] + w / 2, r_lnk['rmse'],
                yerr=[[max(0.0, r_lnk['rmse'] - r_lnk['rmse_lo'])], [max(0.0, r_lnk['rmse_hi'] - r_lnk['rmse'])]],
                fmt='none', ecolor='#b03a2e', elinewidth=1.1, capsize=2.5, zorder=5,
            )
            top_raw = max(r_raw['rmse_hi'], r_raw['rmse'])
            top_lnk = max(r_lnk['rmse_hi'], r_lnk['rmse'])
            ymax_e = max(ymax_e, top_raw, top_lnk)
            ax_e.text(xe[i] - w / 2, top_raw + 0.04, f"{r_raw['rmse']:.2f}", ha='center', va='bottom', fontsize=7.6, color='#444444', rotation=90)
            ax_e.text(xe[i] + w / 2, top_lnk + 0.04, f"{r_lnk['rmse']:.2f}", ha='center', va='bottom', fontsize=7.8, fontweight='bold', color='#111111', rotation=90)

        null_rmse = floor_baselines[ds_name]['rmse']
        ax_e.axhline(null_rmse, color='#555555', ls='--', lw=1.2, zorder=6)
        ax_e.legend(
            handles=[Line2D([0], [0], color='#555555', ls='--', lw=1.2, label=f'ΔG_wt-only floor ({null_rmse:.2f} kcal/mol)')],
            loc='upper right', fontsize=8.0, frameon=True, framealpha=0.94, edgecolor='#dddddd',
        )
        ax_e.set_xticks(xe)
        ax_e.set_xticklabels([SHORT_LABEL.get(m, m) for m in models_rmse], fontsize=8.3, rotation=24, ha='right')
        ax_e.set_ylabel(f"{ds_name}\nPooled RMSE (kcal/mol; lower is better)", fontsize=10.2)
        ax_e.set_ylim(0.0, ymax_e * 1.24)
        ax_e.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)
        ax_e.spines['top'].set_visible(False)
        ax_e.spines['right'].set_visible(False)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.125, hspace=0.38, wspace=0.20)
    fig.canvas.draw()
    for r_i in range(2):
        for c_i in range(2):
            pos = axes[r_i, c_i].get_position()
            fig.text(pos.x0 - 0.055, pos.y1 + 0.025, panel_letters[r_i][c_i], ha='left', va='top', fontsize=14, fontweight='bold')

    out_stem = supp_dir / '_mgnify_rocklin_tobit_all_models'
    style.save(fig, out_stem)
    style.save(fig, out_dir / 'mgnify_rocklin_tobit_all_models')

    # Separate companion annotation file (no embedded title/caption on figure)
    ann_txt = (
        f"Figure: Effect of Applying the Tobit Observation Link Across All Models on Held-Out MGnify and Rocklin de novo Designs\n"
        f"========================================================================================================================\n"
        f"Panels a, b: 4-part held-out MGnify (cens == 0; pooled Spearman rho and pooled RMSE in kcal/mol).\n"
        f"Panels c, d: 4-part held-out Rocklin de novo designs (cens == 0; pooled Spearman rho and pooled RMSE in kcal/mol).\n"
        f"Hatched bars: raw / unlinked model predictions. Solid bars: predictions passed through the fixed cDNA-proteolysis\n"
        f"Tobit observation link h(dG_wt + ddG_hat) - dG_wt with (sigma_y=0.28, mu_f=-0.14, sigma_f=0.50) from msr_analysis/tobit.py.\n"
        f"Dashed line: dG_wt-only floor baseline (constant ddG_hat = mean measured ddG passed through the Tobit link; zero mutation information).\n"
        f"Whiskers: 95% joint mutation x seed bootstrap CIs (B = {B:,} replicates).\n"
        f"Notes:\n"
        f"  * ProSST and ProteinMPNN output uncalibrated log-likelihood/log-odds rather than kcal/mol; they are included in Panels a, c\n"
        f"    for completeness (applying a kcal/mol floor link to uncalibrated log-odds is not unit-consistent) and omitted from RMSE Panels b, d.\n"
        f"  Rosetta Cartesian ddG (3 iterations, scaled by 1/2.94 REU -> kcal/mol) is scored across all 109,581 held-out Rocklin variants (not MGnify).\n"
        f"  † ESM3dG has direct training overlap with MegaScale/cDNA proteolysis.\n"
        f"  Within any single scaffold, dG_wt is constant and h is strictly monotone, so mean per-scaffold Spearman rho is identically unchanged\n"
        f"  (Delta rho = 0.000) for every model.\n"
    )
    atomic_write_text(ann_dir / '_mgnify_rocklin_tobit_all_models.txt', ann_txt)
    print(f'[tobit_all_models] Saved {out_stem}.{{png,pdf}} and annotations/_mgnify_rocklin_tobit_all_models.txt', flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    main(B=args.B, workers=args.workers)
