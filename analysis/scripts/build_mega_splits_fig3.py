#!/usr/bin/env python3
"""Build Supplementary Figure _mega_splits_fig3: Canonical MegaScale (mega_splits)
recreation of Main-Text Figure 3 (panels a, b, c, d), with ALL external datasets
strictly filtered by the four-part homology holdout rule against `mega_splits` train + val
(270 parent domains).

Panels:
  a. External thermostability (8 sets filtered against mega_splits train+val, using PTMUL):
     Ssym, S461, K2369, S783, S2648, Q3421, S8754, PTMUL.
     All 10 models present, plus Berger (1982) p_IUT callouts where ESM-MSR beats all clean comparators.
  b. Held-out benchmarks (matching Main Fig. 3b 5-column layout):
     MegaScale test (28 test domains), MGnify avg. (held-out WTs), Rocklin avg. (held-out WTs),
     ProteinGym avg. (131 held-out assays), Domainome avg. (275 held-out domains).
     All canonical transfer models (including Mutate Everything on MGnify & Rocklin) complete.
  c. ProteinGym 5-category Δρ versus canonical independent-masked ESM3-small-open for σ = 0 -> 0.5 -> 1.0
     (131 held-out colored dots; 86 mega_splits train+val-homologous grey x; Holm-adjusted p-values).
  d. External Thermostability (pooled & deduplicated 8 held-out sets incl. PTMUL) vs. Non-Stability
     ProteinGym (125 held-out assays: Expr [18], Act [35], Bind [9], Org. fit. [63])
     continuous 2-way Pareto frontier across all 9 clean models + 36 pairs
     (scale-matched on canonical `tsuboyama_mega_val`).

Usage:
    PYTHONPATH=src:analysis:analysis/scripts:. python analysis/scripts/build_mega_splits_fig3.py --B 1000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
from msr_analysis import models as M
from msr_analysis import proteingym as PG
from msr_analysis import style
from msr_analysis.boot import bootstrap_rho, ci
from msr_analysis.external import EXT_ORDER, seed_frame
from msr_analysis.mgnify import load_mgnify
from msr_analysis.paths import (
    ESM3_S0_PGYM_WT,
    FINAL_PGYM_WT,
    PUBLIC,
    REFERENCE,
    atomic_to_csv,
    atomic_write_text,
    resolve_family_dir,
    results_dir,
)
from msr_analysis.registry import LABEL, MODELS
from msr_analysis.stats import boot_domain_seeds, holm, make_domain_seed_draws

from pipelines import p04_mgnify_rocklin as p04
from pipelines import p05_summary_main as p05
from _mega_splits_data import (
    FINAL_MGNIFY_S05,
    add_mega_sigma05_to_frame,
    load_mega_ext_frame,
    load_mega_mgnify_rocklin_msr,
    load_mega_pgym_assay_preds,
    load_mega_pgym_per_dms,
    mega_heldout_ids,
)
from _si_esm3_loaders import ESM3_L_NAME, ESM3_M_NAME, load_model_on_frame
from pairwise_ensemble_heatmap import EXT12_DDG, _extract_model_seeds, _safe_rho, _weighted_spearman_fast, canonical_thermo_id


def _weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    if int(ok.sum()) < 3:
        return np.nan
    xv, yv, wv = x[ok], y[ok], w[ok]
    if np.ptp(xv) == 0 or np.ptp(yv) == 0:
        return np.nan
    # Weighted midranks via argsort + cumsum
    def _wrank(a: np.ndarray, wt: np.ndarray) -> np.ndarray:
        ord_i = np.argsort(a, kind='mergesort')
        a_s = a[ord_i]
        w_s = wt[ord_i]
        cs = np.cumsum(w_s)
        # Handle ties cleanly
        diff = np.empty(len(a_s) + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        diff[1:-1] = a_s[1:] != a_s[:-1]
        starts = np.flatnonzero(diff[:-1])
        ends = np.flatnonzero(diff[1:])
        lo = np.where(starts > 0, cs[np.maximum(starts - 1, 0)], 0.0)
        hi = cs[ends]
        ranks_s = np.repeat(0.5 * (lo + hi), ends - starts + 1)
        out_r = np.empty(len(a_s), dtype=float)
        out_r[ord_i] = ranks_s
        return out_r

    rx = _wrank(xv, wv)
    ry = _wrank(yv, wv)
    sw = float(wv.sum())
    mx = float(np.dot(wv, rx)) / sw
    my = float(np.dot(wv, ry)) / sw
    dx, dy = rx - mx, ry - my
    vx = float(np.dot(wv, dx * dx))
    vy = float(np.dot(wv, dy * dy))
    if vx <= 0 or vy <= 0:
        return np.nan
    return float(np.dot(wv, dx * dy) / np.sqrt(vx * vy))

EXT8_MAIN_3A = ['ssym', 's461', 'k2369', 's783', 's2648', 'q3421', 's8754', 'ptmul']
EXT12_MAIN_3D = list(EXT12_DDG)  # ssym, s461, s669, k2369, k3822, s783, s2648, q3421, s8754, ptmul, ptmuld, m1261
MULTI_MAIN_3D = ('m1261', 'ptmul', 'ptmuld')
MAIN_3A_MODELS = list(M.ordered(M.UNIFIED + ['ESM-MSR σ=0.5']))
NONSTAB_CATS = ('Expression', 'Activity', 'Binding', 'OrganismalFitness')
ALL5_CATS = ('Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness')
CLEAN9_MODELS = [
    'ProSST', 'ProteinMPNN', 'ESM3-small-open',
    'ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS', 'Rosetta',
]


def _fmt_piut(p: float) -> str:
    if p <= 1.5e-4:
        return '<10^{-4}'
    if p < 0.01:
        return f'={p:.4f}'
    return f'={p:.3f}'


def _paired_iut_from_reps(reps_by_m: dict[str, np.ndarray], clean_comps: list[str], target: str = 'ESM-MSR') -> float:
    """One-sided Berger (1982) intersection-union p-value: max_c P*(ESM-MSR <= c)."""
    if target not in reps_by_m:
        return np.nan
    r_tgt = np.asarray(reps_by_m[target], dtype=float)
    ps = []
    for c in clean_comps:
        if c == target or c not in reps_by_m:
            continue
        diff = r_tgt - np.asarray(reps_by_m[c], dtype=float)
        fin = diff[np.isfinite(diff)]
        if len(fin) == 0:
            continue
        ps.append(float((int(np.sum(fin <= 0.0)) + 1) / (len(fin) + 1)))
    return float(max(ps)) if ps else np.nan


def _p_to_stars(p: float) -> str:
    if not np.isfinite(p):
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


# ----------------------------------------------------------------------------------------------
# Panel a: External thermostability (exact 8 Main Fig. 3a sets held-out vs mega_splits train+val;
#          all 11 Main Fig. 3a models including GeoDDG-3D & ESM3ΔG with red overlap rings)
# ----------------------------------------------------------------------------------------------
def compute_panel_a(B: int = 100) -> tuple[dict, dict[str, tuple[int, int]], dict[str, D.Frame]]:
    """Compute Panel a summary table on mega_splits train+val held-out Main Fig. 3a sets (8 sets, 11 models)."""
    leak_df = pd.read_csv(REFERENCE / 'leak_audit_matrix.csv')
    # Match Main Fig. 3a leak_flag tiers exactly (strong overlap tiers #, M, m, P, H; exclude weak homolog h)
    strong_sups = {'#', 'ᴹ', 'ᵐ', 'ᴾ', 'ᴴ'}
    leak_pairs: set[tuple[str, str]] = set()
    for raw_m, disp_m in (('GeoDDG-3D', 'GeoDDG-3D'), ('ESM3dG', 'ESM3ΔG')):
        for r in leak_df[leak_df['model'] == raw_m].itertuples():
            sup = str(getattr(r, 'sup', '') or '').strip()
            if sup in strong_sups:
                leak_pairs.add((str(r.dataset).lower(), disp_m))

    frames_clean: dict[str, D.Frame] = {}
    counts_info: dict[str, tuple[int, int]] = {}
    iut_a: dict[str, float] = {}
    rows = []
    models_eval = list(MAIN_3A_MODELS)

    for ds in EXT8_MAIN_3A:
        fr_full = D.load_frame(ds, refresh=False)
        n_orig = len(fr_full.spine)
        fr = load_mega_ext_frame(ds, holdout_clean=True)
        frames_clean[ds] = fr
        counts_info[ds] = (len(fr.spine), n_orig)
        fr_s, keys_used = seed_frame(ds, fr, models=models_eval)
        pt, rp = bootstrap_rho({ds: fr_s}, list(fr_s.preds), kind='mutation', B=B, seed=21, per_protein=False)
        clean_comps = [
            m for m in models_eval
            if m not in ('ESM-MSR', 'ESM-MSR σ=0.5') and (ds, m) not in leak_pairs and m in rp[ds]
        ]
        iut_a[ds] = _paired_iut_from_reps(rp[ds], clean_comps, target='ESM-MSR')
        for m in models_eval:
            if m not in pt[ds]:
                continue
            val = float(pt[ds][m][0])
            lo, hi = ci(rp[ds][m])
            k_used = keys_used.get(m, '')
            m_obj = M.BY_NAME[m]
            ver = ('singles' if m_obj.two_versions and k_used == m_obj.single
                   else ('doubles' if m_obj.two_versions else ''))
            rows.append(dict(
                dataset=ds, model=m, key=k_used, version=ver,
                rho=val, lo=float(lo), hi=float(hi),
                n_kept=len(fr.spine), n_orig=n_orig,
                leak_flag=((ds, m) in leak_pairs),
            ))

    S = pd.DataFrame(rows)
    msr_order = S[S['model'] == 'ESM-MSR'].set_index('dataset')['rho'].to_dict()
    sets = list(EXT8_MAIN_3A)  # Exact Main Figure 3a column order
    raw_vec = np.array([float(iut_a.get(ds, np.nan)) for ds in sets], dtype=float)
    iut_holm = {ds: float(ph) for ds, ph in zip(sets, holm(raw_vec))}
    ymin = min(0.10, float(np.floor((np.nanmin(S['lo']) - 0.03) * 20) / 20))
    th = dict(S=S, sets=sets, val=msr_order, models=models_eval, ymin=ymin, iut=iut_a, iut_holm=iut_holm)
    return th, counts_info, frames_clean


# ----------------------------------------------------------------------------------------------
# Panel b: OOD benchmarks (MGnify, Rocklin, ProteinGym, Domainome) held-out vs mega_splits train+val
# ----------------------------------------------------------------------------------------------
def _compute_mgnify_rocklin_clean(B: int = 100) -> dict:
    """Compute per-WT mean Spearman's ρ on mega_splits train+val held-out MGnify & Rocklin
    for split-invariant models + canonical FINAL_p0_mega."""
    results: dict[str, tuple[int, dict]] = {}
    for ds_label, run_key, hold_key, src_dir in (
        ('MGnify', 'all', 'mgnify', 'mgnify'),
        ('Rocklin', 'rdenovo', 'rocklin_denovo', 'rocklin_denovo'),
    ):
        from msr_analysis.paths import FINAL_MGNIFY, MSR_ROOT, resolve_family_dir
        clean_wts = mega_heldout_ids(hold_key)
        # Load FINAL_p0_mega predictions directly (contains uid, code_wt, n_mut, ddG_ML, in_range_1_5, cens)
        p1 = resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0_mega') / 's1' / run_key / 'predictions.csv.gz'
        use_c = ['uid', 'code_wt', 'n_mut', 'ddG_ML', 'in_range_1_5', 'wt_lora_pred', 'combined_pred']
        d0 = pd.read_csv(p1, usecols=use_c, low_memory=False)
        m_ok = d0['in_range_1_5'].astype(bool) & np.isfinite(d0['ddG_ML'].to_numpy(float)) & d0['code_wt'].astype(str).isin(clean_wts)
        d = d0.loc[m_ok].copy()
        vc = d['code_wt'].astype(str).value_counts()
        ge10 = set(vc[vc >= 10].index)
        d = d[d['code_wt'].astype(str).isin(ge10)].reset_index(drop=True)
        ids = d['uid'].astype(str).to_numpy(dtype=object)
        y = d['ddG_ML'].to_numpy(dtype=float)
        n_mut = d['n_mut'].to_numpy()
        codes_str = d['code_wt'].astype(str).to_numpy()
        uniq_wts, code_idx = np.unique(codes_str, return_inverse=True)
        n_wts = len(uniq_wts)

        # Build per-WT (n_wts x n_seeds) ρ matrices for available models
        wt_mats: dict[str, tuple[np.ndarray, bool]] = {}

        # 1. ESM-MSR (FINAL_p0_mega, σ = 1.0 and σ = 0.5, 3 seeds: WT on singles, Dual combined on multi)
        msr_arrs = [np.where(n_mut == 1, d['wt_lora_pred'].to_numpy(float), d['combined_pred'].to_numpy(float))]
        for sd in (2, 3):
            ps = resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0_mega') / f's{sd}' / run_key / 'predictions.csv.gz'
            ds_df = pd.read_csv(ps, usecols=['uid', 'wt_lora_pred', 'combined_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
            msr_arrs.append(np.where(n_mut == 1, ds_df['wt_lora_pred'].to_numpy(float), ds_df['combined_pred'].to_numpy(float)))
        wt_mats['ESM-MSR'] = (
            np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in msr_arrs]),
            False,
        )

        msr05_arrs = []
        for sd in (1, 2, 3):
            ps = resolve_family_dir(FINAL_MGNIFY_S05, 'FINAL_p0_mega') / f's{sd}' / run_key / 'predictions.csv.gz'
            if ps.exists():
                ds_df = pd.read_csv(ps, usecols=['uid', 'wt_lora_pred', 'combined_pred'], low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
                msr05_arrs.append(np.where(n_mut == 1, ds_df['wt_lora_pred'].to_numpy(float), ds_df['combined_pred'].to_numpy(float)))
        if len(msr05_arrs) == 3:
            wt_mats['ESM-MSR σ=0.5'] = (
                np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in msr05_arrs]),
                False,
            )

        # 1b. Canonical mega_splits transfer baselines on MGnify & Rocklin: deployed singles + multi
        is_sing_mr = (n_mut == 1)
        for disp_m, tpl, col_spec in (
            ('ThermoMPNN', 'thermompnn_mega_s{}', ('pred_single_additive', 'pred_combined')),
            ('SPURS', 'spurs_mega_ta_s{}', ('SPURS_single', 'SPURS_multi')),
        ):
            bl_arrs = []
            for sd in (1, 2, 3):
                arr_bl = p04._read_chunks_deployed(tpl, sd, src_dir, col_spec, ids, is_sing_mr)
                if arr_bl is not None and np.isfinite(arr_bl).any():
                    bl_arrs.append(arr_bl)
            if bl_arrs:
                wt_mats[disp_m] = (
                    np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in bl_arrs]),
                    False,
                )

        # Canonical Mutate Everything: deployed Stage 1 (singles) + Stage 2 (multi) on both Rocklin & MGnify (all 91/91 shards)
        me_arrs = []
        for sd in (1, 2, 3):
            me2_dir = FINAL_MGNIFY / 'baselines' / f'me_mega_st2_s{sd}'
            me1_dir = FINAL_MGNIFY / 'baselines' / f'me_mega_st1_s{sd}'
            if run_key == 'rdenovo':
                f2 = me2_dir / 'results_rocklin_denovo.csv'
                f1 = me1_dir / 'results_rocklin_denovo.csv'
                if f2.exists():
                    dm2 = pd.read_csv(f2, usecols=['pdb_id', 'mut_info', 'scores'])
                    sm2 = pd.Series(dm2['scores'].to_numpy(float), index=(dm2['pdb_id'].astype(str) + '_' + dm2['mut_info'].astype(str)).to_numpy())
                    a2 = sm2[~sm2.index.duplicated()].reindex(ids).to_numpy(float)
                    if f1.exists():
                        dm1 = pd.read_csv(f1, usecols=['pdb_id', 'mut_info', 'scores'])
                        sm1 = pd.Series(dm1['scores'].to_numpy(float), index=(dm1['pdb_id'].astype(str) + '_' + dm1['mut_info'].astype(str)).to_numpy())
                        a1 = sm1[~sm1.index.duplicated()].reindex(ids).to_numpy(float)
                        if np.isfinite(a1[is_sing_mr]).all():
                            a2 = np.where(is_sing_mr, a1, a2)
                    me_arrs.append(a2)
            else:
                fs2_mg = sorted(me2_dir.glob('results_mgnify_*.csv'))
                fs1_mg = sorted(me1_dir.glob('results_mgnify_*.csv'))
                if len(fs2_mg) >= 80:
                    dm2 = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs2_mg], ignore_index=True)
                    sm2 = pd.Series(dm2['scores'].to_numpy(float), index=(dm2['pdb_id'].astype(str) + '_' + dm2['mut_info'].astype(str)).to_numpy())
                    a2 = sm2[~sm2.index.duplicated()].reindex(ids).to_numpy(float)
                    if len(fs1_mg) >= 80:
                        dm1 = pd.concat([pd.read_csv(f, usecols=['pdb_id', 'mut_info', 'scores']) for f in fs1_mg], ignore_index=True)
                        sm1 = pd.Series(dm1['scores'].to_numpy(float), index=(dm1['pdb_id'].astype(str) + '_' + dm1['mut_info'].astype(str)).to_numpy())
                        a1 = sm1[~sm1.index.duplicated()].reindex(ids).to_numpy(float)
                        if np.isfinite(a1[is_sing_mr]).all():
                            a2 = np.where(is_sing_mr, a1, a2)
                    me_arrs.append(a2)
        if me_arrs:
            wt_mats['MutateEverything'] = (
                np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in me_arrs]),
                False,
            )

        # 2. Split-invariant Zero-shot: ProSST (WT-view everywhere), ProteinMPNN, ESM3-small-open
        ps_wt = p04._read_chunks('prosst', None, src_dir, 'prosst')
        if ps_wt is not None:
            v_ps = ps_wt.reindex(ids).to_numpy(float)
            wt_mats['ProSST'] = (p04._scaffold_rho_per_seed(code_idx, n_wts, v_ps, y)[:, None], False)

        # ProteinMPNN (3 seeds if available, else 1)
        pm_arrs = []
        for s_tag in (1, 2, 3):
            s_pm = p04._read_chunks(f'proteinmpnn_s{s_tag}', None, src_dir, 'mpnn_score')
            if s_pm is not None:
                pm_arrs.append(s_pm.reindex(ids).to_numpy(float))
        if not pm_arrs:
            s_pm = p04._read_chunks('proteinmpnn', None, src_dir, 'mpnn_score')
            if s_pm is not None:
                pm_arrs = [s_pm.reindex(ids).to_numpy(float)]
        if pm_arrs:
            wt_mats['ProteinMPNN'] = (
                np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in pm_arrs]),
                False,
            )

        # ESM3-small-open (independent masking true zero-shot on MGnify/Rocklin)
        # Check catalog independent file first, fallback to _read_esm3_wt
        from msr_analysis.paths import MSR_ROOT
        esm3_ind_p = MSR_ROOT / 'esm3_zeroshot_catalog' / 'esm3-small-open-true-zs' / 'independent' / ('rocklin' if run_key == 'rdenovo' else 'mgnify') / 'predictions.csv.gz'
        if esm3_ind_p.exists():
            hdr_e = set(pd.read_csv(esm3_ind_p, nrows=0).columns)
            use_e = ['uid'] + [c for c in ('wt_lora_pred', 'mt_lora_pred', 'combined_pred') if c in hdr_e]
            de = pd.read_csv(esm3_ind_p, usecols=use_e, low_memory=False).drop_duplicates('uid').set_index('uid').reindex(ids)
            ew = de['wt_lora_pred'].to_numpy(float) if 'wt_lora_pred' in de else np.full(len(ids), np.nan)
            em = de['mt_lora_pred'].to_numpy(float) if 'mt_lora_pred' in de else (de['combined_pred'].to_numpy(float) if 'combined_pred' in de else ew)
            v_e3 = np.where(n_mut == 1, ew, np.where(np.isfinite(em), em, ew))
        else:
            v_e3 = p04._read_esm3_wt(ids)
        if v_e3 is not None and np.isfinite(v_e3).mean() > 0.8:
            wt_mats['ESM3-small-open'] = (p04._scaffold_rho_per_seed(code_idx, n_wts, v_e3, y)[:, None], False)

        # 3. Supervised: GeoDDG-3D, ESM3ΔG (both flagged for overlap on MGnify & Rocklin per SI Table S5), Rosetta (Rocklin)
        for disp_m, hdir in (('GeoDDG-3D', 'geoddg'), ('ESM3ΔG', 'esm3dg')):
            vh = p04._read_harness(hdir, ids)
            if vh is not None and np.isfinite(vh).mean() > 0.8:
                wt_mats[disp_m] = (p04._scaffold_rho_per_seed(code_idx, n_wts, vh, y)[:, None], True)
        if run_key == 'rdenovo':
            ros_list = p04._read_rosetta_rocklin(ids)
            if ros_list is not None:
                wt_mats['Rosetta'] = (
                    np.column_stack([p04._scaffold_rho_per_seed(code_idx, n_wts, a, y) for a in ros_list]),
                    False,
                )

        # Joint WT x seed bootstrap (with shared d_cnt / s_w for paired Berger p_IUT)
        d_cnt, s_w = make_domain_seed_draws(n_wts, B=B, seed=41 if run_key == 'all' else 42, seed_counts=(3,))
        mod_stats = {}
        reps_map: dict[str, np.ndarray] = {}
        for m_name, (mat, is_ov) in wt_mats.items():
            # Restrict to WTs where this model is finite
            fin_wt = np.all(np.isfinite(mat), axis=1)
            cov = float(fin_wt.mean())
            if cov < 0.80:
                continue
            if fin_wt.all():
                pt_v, reps_v = boot_domain_seeds(mat, B=B, counts=d_cnt, seed_weights=s_w if mat.shape[1] > 1 else None)
            else:
                mat_sub = mat[fin_wt]
                dc_s, sw_s = make_domain_seed_draws(len(mat_sub), B=B, seed=43, seed_counts=(3,))
                pt_v, reps_v = boot_domain_seeds(mat_sub, B=B, counts=dc_s, seed_weights=sw_s if mat_sub.shape[1] > 1 else None)
            lo_v, hi_v = ci(reps_v)
            mod_stats[m_name] = (float(pt_v), float(lo_v), float(hi_v), int(fin_wt.sum()), cov, is_ov)
            if fin_wt.all():
                reps_map[m_name] = reps_v
        clean_comps = [m for m, (_, _, _, _, _, is_ov) in mod_stats.items() if not is_ov and m not in ('ESM-MSR', 'ESM-MSR σ=0.5')]
        p_iut_mr = _paired_iut_from_reps(reps_map, clean_comps, target='ESM-MSR')
        results[ds_label] = (n_wts, mod_stats, p_iut_mr)
    return results


def _compute_mega_test_panel_b(B: int = 100) -> tuple[dict[str, float], dict[str, tuple[float, float]], int, float]:
    """Per-domain mean Spearman's rho and paired Berger p_IUT on canonical `tsuboyama_mega_test` (28 domains)."""
    from pipelines._tsu_common import per_library, rho_fn

    fr_raw = add_mega_sigma05_to_frame('tsuboyama_mega_test', D.load_frame('tsuboyama_mega_test', refresh=False))
    sp = fr_raw.spine
    use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
    is_dbl = sp['n_mut'].to_numpy() >= 2

    def _comp(k_s: str, k_d: str) -> np.ndarray | None:
        if k_s not in fr_raw.preds or k_d not in fr_raw.preds:
            return None
        out = fr_raw.preds[k_s].copy()
        out[:, is_dbl] = fr_raw.preds[k_d][:, is_dbl]
        return out

    preds_map = {
        'ProSST': fr_raw.preds.get('prosst'),
        'ProteinMPNN': fr_raw.preds.get('pmpnn'),
        'ESM3-small-open': _comp('msrrel@0:wt', 'msrrel@0:comb'),
        'ESM-MSR σ=0.5': _comp('msrp0@0.5:wt', 'msrp0@0.5:comb'),
        'ESM-MSR': _comp('msrp0:wt', 'msrp0:comb'),
        'MutateEverything': _comp('me1', 'me2'),
        'ThermoMPNN': _comp('tmpnn', 'tmpnnd'),
        'SPURS': _comp('spurs', 'spursm'),
        'GeoDDG-3D': fr_raw.preds.get('geoddg'),
        'Rosetta': fr_raw.preds.get('rosetta'),
        'ESM3ΔG': fr_raw.preds.get('esm3dg'),
    }
    preds_map = {k: v for k, v in preds_map.items() if v is not None}
    fr_all = D.Frame('tsu_mega_test', sp, preds_map)
    vmap = {m: per_library(fr_all, m, use, rho_fn, 3) for m in preds_map}
    common_d = sorted(set.intersection(*(set(v.index) for v in vmap.values())))
    d_cnt, s_w = make_domain_seed_draws(len(common_d), B=B, seed=101, seed_counts=(3,))
    pts, cis_out, reps_out = {}, {}, {}
    for m, df_v in vmap.items():
        arr = df_v.reindex(common_d).to_numpy(float)
        pt, reps = boot_domain_seeds(arr, B=B, counts=d_cnt, seed_weights=s_w if arr.shape[1] > 1 else None)
        pts[m] = float(pt)
        lo_v, hi_v = ci(reps)
        cis_out[m] = (float(lo_v), float(hi_v))
        reps_out[m] = reps
    clean_comps = [m for m in reps_out if m not in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3ΔG', 'GeoDDG-3D')]
    p_iut_ms = _paired_iut_from_reps(reps_out, clean_comps, target='ESM-MSR')
    return pts, cis_out, len(common_d), p_iut_ms


def compute_panel_b_and_c(B: int = 100) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute Panel b (4 OOD benchmarks) and Panel c (PGym σ=0 -> 1.0) on mega_splits train+val holdout."""
    # 1. ProteinGym: all 217 assays, flagged by mega_splits train+val holdout (131 kept, 86 excluded)
    ref_all = PG.pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    all_dms = list(ref_all.index)
    clean_pg = mega_heldout_ids('proteingym')
    clean_dms = [d for d in all_dms if d in clean_pg]
    cats_clean = ref_all.loc[clean_dms, 'category']

    # Split-invariant PGym models (zero-shot + supervised)
    _, seeds_base = PG.load_all_models_pgym(heldout=False, drop_large=False)
    # Canonical mega_splits transfer models on PGym
    mega_pg_seeds = load_mega_pgym_per_dms(all_dms)

    seeds_clean: dict[str, pd.DataFrame] = {}
    for m in ('ProSST', 'ProteinMPNN', 'ESM3-small-open', 'GeoDDG-3D', 'Rosetta', 'ESM3ΔG'):
        if m in seeds_base:
            seeds_clean[m] = seeds_base[m].reindex(clean_dms)
    for m in ('ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS'):
        seeds_clean[m] = mega_pg_seeds[m].reindex(clean_dms)

    pg_boot_df, pg_reps = PG.boot_pgym_categories(seeds_clean, cats_clean, B=B)
    pg_avg_reps = {m: cols['PG avg'] for m, cols in pg_reps.items() if isinstance(cols, dict) and 'PG avg' in cols}
    p_iut_pg = _paired_iut_from_reps(
        pg_avg_reps,
        [m for m in pg_avg_reps if m not in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3ΔG', 'GeoDDG-3D')],
        target='ESM-MSR',
    )

    # 2. Domainome (clean domains under mega_splits train+val holdout)
    fr_dom = load_mega_ext_frame('domainome', holdout_clean=True)
    dom_models = [m for m in M.ordered(M.UNIFIED + ['ESM-MSR σ=0.5']) if m != 'Rosetta']
    dom_s, _ = seed_frame('domainome', fr_dom, models=dom_models)
    pt_d, rp_d = bootstrap_rho({'domainome': dom_s}, list(dom_s.preds), kind='protein', B=B, seed=30, per_protein=True)
    n_dom = int(pt_d['domainome']['ESM-MSR'][3])
    p_iut_dom = _paired_iut_from_reps(
        rp_d['domainome'],
        [m for m in rp_d['domainome'] if m not in ('ESM-MSR', 'ESM-MSR σ=0.5', 'ESM3ΔG', 'GeoDDG-3D')],
        target='ESM-MSR',
    )

    # 3. MegaScale canonical test (28 domains) + MGnify & Rocklin (held-out vs mega_splits train+val)
    ms_pts, ms_cis, n_ms_dom, p_iut_ms = _compute_mega_test_panel_b(B=B)
    mg_rk = _compute_mgnify_rocklin_clean(B=B)

    # Assemble Panel b dictionary matching Main Figure 3b 5-column layout
    model_order_b = list(M.ordered(M.UNIFIED + ['ESM-MSR σ=0.5']))
    table_b: dict[tuple[str, str], float] = {}
    cis_b: dict[tuple[str, str], tuple[float, float]] = {}
    rings_b: set[tuple[str, str]] = set()
    hollow_b: set[tuple[str, str]] = set()

    for m, v in ms_pts.items():
        table_b[('MegaScale', m)] = v
        cis_b[('MegaScale', m)] = ms_cis[m]
    if ('MegaScale', 'ProSST') in table_b:
        hollow_b.add(('MegaScale', 'ProSST'))
    if ('MegaScale', 'ESM3ΔG') in table_b:
        rings_b.add(('MegaScale', 'ESM3ΔG'))
    if ('MegaScale', 'GeoDDG-3D') in table_b:
        rings_b.add(('MegaScale', 'GeoDDG-3D'))

    n_mg, mg_stats, p_iut_mg = mg_rk['MGnify']
    n_rk, rk_stats, p_iut_rk = mg_rk['Rocklin']
    for m, (v, lo, hi, _ns, _cov, is_ov) in mg_stats.items():
        table_b[('x0', m)] = v
        cis_b[('x0', m)] = (lo, hi)
        if is_ov:
            rings_b.add(('x0', m))
    if ('x0', 'ProSST') in table_b:
        hollow_b.add(('x0', 'ProSST'))
    for m, (v, lo, hi, _ns, _cov, is_ov) in rk_stats.items():
        table_b[('x1', m)] = v
        cis_b[('x1', m)] = (lo, hi)
        if is_ov:
            rings_b.add(('x1', m))
    if ('x1', 'ProSST') in table_b:
        hollow_b.add(('x1', 'ProSST'))
    for r in pg_boot_df[pg_boot_df['column'] == 'PG avg'].itertuples():
        table_b[('PG avg', r.model)] = float(r.value)
        cis_b[('PG avg', r.model)] = (float(r.lo), float(r.hi))
    if ('PG avg', 'ProSST') in table_b:
        hollow_b.add(('PG avg', 'ProSST'))
    for m_ov in ('GeoDDG-3D', 'ESM3ΔG'):
        if ('PG avg', m_ov) in table_b:
            rings_b.add(('PG avg', m_ov))

    for m in pt_d['domainome']:
        table_b[('Domainome', m)] = float(pt_d['domainome'][m][0])
        lo_d, hi_d = ci(rp_d['domainome'][m])
        cis_b[('Domainome', m)] = (float(lo_d), float(hi_d))
        if M.BY_NAME[m].two_versions:
            hollow_b.add(('Domainome', m))
    for m_ov in ('GeoDDG-3D', 'ESM3ΔG'):
        if ('Domainome', m_ov) in table_b:
            rings_b.add(('Domainome', m_ov))

    panel_b = dict(
        groups=['MegaScale', 'x0', 'x1', 'PG avg', 'Domainome'],
        labels=[
            f'MegaScale test\n({n_ms_dom} test\ndomains)',
            f'MGnify avg.\n({n_mg:,} held-out\nWTs)',
            f'Rocklin avg.\n({n_rk:,} held-out\nWTs)',
            f'ProteinGym avg.\n({len(clean_dms)} held-out\nassays)',
            f'Domainome avg.\n({n_dom} held-out\ndomains)',
        ],
        models=model_order_b,
        table=table_b,
        cis=cis_b,
        hollow=hollow_b,
        rings=rings_b,
        iut={
            'MegaScale': p_iut_ms,
            'x0': p_iut_mg,
            'x1': p_iut_rk,
            'PG avg': p_iut_pg,
            'Domainome': p_iut_dom,
        },
        n_ms=n_ms_dom,
        n_mg=n_mg,
        n_rk=n_rk,
        n_pg=len(clean_dms),
        n_dom=n_dom,
        has_me_mg=('x0', 'MutateEverything') in table_b,
    )

    # 4. Panel c: ProteinGym σ = 0 (independent-masked ESM3-small-open) -> σ = 0.5 -> σ = 1.0 (FINAL_p0_mega WT-view)
    s0_df = PG.load_final_pgym_seeds(family='FINAL_p0', mode='wt', sigma=0.0, dms_ids=all_dms, seeds=(1,), heldout=False)
    s0_ser = s0_df.iloc[:, 0]
    s05_df = mega_pg_seeds['ESM-MSR σ=0.5 (WT)'].reindex(all_dms)
    s05_mean = s05_df.mean(axis=1)
    s1_df = mega_pg_seeds['ESM-MSR (WT)'].reindex(all_dms)
    s1_mean = s1_df.mean(axis=1)

    t_c = pd.DataFrame({
        'DMS_id': all_dms,
        'category': ref_all['category'].to_numpy(),
        'uniprot': ref_all['uniprot'].to_numpy(),
        'homologous': ~ref_all.index.isin(clean_pg),
        'rho_s0': s0_ser.reindex(all_dms).to_numpy(float),
        'rho_s05': s05_mean.reindex(all_dms).to_numpy(float),
        'rho_s1': s1_mean.reindex(all_dms).to_numpy(float),
        'delta_s05': (s05_mean - s0_ser).reindex(all_dms).to_numpy(float),
        'delta_s1': (s1_mean - s0_ser).reindex(all_dms).to_numpy(float),
    }).set_index('DMS_id')

    # Paired UniProt-grouped x seed bootstrap p-values for Δρ(σ=0.5 vs 0) and Δρ(σ=1.0 vs 0) per category
    def _boot_cat_delta(sdf: pd.DataFrame, sub_ids: list[str], seed_i: int) -> tuple[float, float, int]:
        delta_mat = (sdf.reindex(sub_ids).to_numpy(float) - s0_ser.reindex(sub_ids).to_numpy(float)[:, None])
        unips = ref_all.loc[sub_ids, 'uniprot'].astype(str).to_numpy()
        df_u = pd.DataFrame(delta_mat, index=sub_ids)
        df_u['u'] = unips
        u_mat = df_u.groupby('u').mean().to_numpy(float)
        u_mat = u_mat[np.all(np.isfinite(u_mat), axis=1)]
        if len(u_mat) >= 2:
            dc_u, sw_u = make_domain_seed_draws(len(u_mat), B=B, seed=seed_i, seed_counts=(3,))
            pt_u, rep_u = boot_domain_seeds(u_mat, B=B, counts=dc_u, seed_weights=sw_u)
            p_two = min(
                1.0,
                2.0 * min(
                    float((int(np.sum(rep_u <= 0.0)) + 1) / (B + 1)),
                    float((int(np.sum(rep_u >= 0.0)) + 1) / (B + 1)),
                ),
            )
            return float(pt_u), float(p_two), len(u_mat)
        return (float(np.nanmean(u_mat)) if len(u_mat) else np.nan), np.nan, len(u_mat)

    p_rows = []
    for ci_idx, cat in enumerate(ALL5_CATS):
        sub_ids = [d for d in clean_dms if ref_all.loc[d, 'category'] == cat]
        pt05, p05_v, nu05 = _boot_cat_delta(s05_df, sub_ids, 61 + ci_idx)
        pt1, p1_v, nu1 = _boot_cat_delta(s1_df, sub_ids, 71 + ci_idx)
        p_rows.append(dict(
            category=cat, n_kept=len(sub_ids), n_total=int((ref_all['category'] == cat).sum()),
            n_uniprot_s05=nu05, mean_delta_s05=pt05, p_two_s05=p05_v,
            n_uniprot=nu1, mean_delta=pt1, p_two=p1_v,
        ))
    p_c = pd.DataFrame(p_rows).set_index('category')
    # Step-down Holm-Bonferroni correction per fixed sigma across the m = 5 categories (matching Main Fig. 3c)
    p_c['p_holm_s05'] = np.asarray(holm(p_c['p_two_s05']), dtype=float)
    p_c['p_holm'] = np.asarray(holm(p_c['p_two']), dtype=float)
    return panel_b, t_c, p_c, mega_pg_seeds


# ----------------------------------------------------------------------------------------------
# Panel d: EXT12 (held-out) vs Non-Stability PGym (125 held-out assays) single-model Pareto
#          (mirroring Main Figure 3d: 9 canonical clean models + ESM3-medium/large + ESMC/ESMC-MSR)
# ----------------------------------------------------------------------------------------------
def _base_ext_ds(ds: str) -> str:
    return {'m1261c': 'm1261', 'ptmulc': 'ptmul'}.get(ds, ds)


def _pareto_mask_2d(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    n = len(xs)
    keep = np.zeros(n, dtype=bool)
    for i in range(n):
        if not (np.isfinite(xs[i]) and np.isfinite(ys[i])):
            continue
        dom = False
        for j in range(n):
            if i == j or not (np.isfinite(xs[j]) and np.isfinite(ys[j])):
                continue
            if xs[j] >= xs[i] and ys[j] >= ys[i] and (xs[j] > xs[i] or ys[j] > ys[i]):
                dom = True
                break
        if not dom:
            keep[i] = True
    return keep


def _staircase_2d(xs: np.ndarray, ys: np.ndarray) -> tuple[list[float], list[float]]:
    ord_i = np.argsort(xs)
    px, py = xs[ord_i], ys[ord_i]
    sx, sy = [float(px[0])], [float(py[0])]
    for i in range(1, len(px)):
        sx.extend([float(px[i]), float(px[i])])
        sy.extend([float(py[i - 1]), float(py[i])])
    return sx, sy


def compute_panel_d(
    frames_clean: dict[str, D.Frame],
    B: int = 100,
) -> dict:
    """Compute single-model External Thermostability (12 held-out ΔΔG sets) vs. Non-Stability
    ProteinGym (125 held-out assays) Pareto frontier on canonical `mega_splits`, mirroring Main
    Figure 3d (no 2-way ensembles; includes ESM3-medium/large, ESMC-600M/6B zero-shot, and
    canonical ESMC-600M-MSR / ESMC-6B-MSR at σ = 0.5 and 1.0, plus additive counterparts).
    """
    from msr_analysis.paths import ESM3_S0_PGYM_COMB, MSR_ROOT, P0, PGYM_REF_CSV, runner_folder

    # --- 1. Deduplicated held-out Main Fig. 3d 12-ΔΔG spine (EXT12_MAIN_3D = EXT12_DDG: incl. PTMUL, PTMUL-D, M1261) ---
    frames_d: dict[str, D.Frame] = dict(frames_clean)
    for ds in EXT12_MAIN_3D:
        if ds not in frames_d:
            frames_d[ds] = load_mega_ext_frame(ds, holdout_clean=True)

    y_parts, cl_parts, cid_parts = [], [], []
    per_ds_canon: dict[str, list[np.ndarray]] = {m: [] for m in CLEAN9_MODELS}
    per_ds_add: dict[str, list[np.ndarray]] = {m: [] for m in CLEAN9_MODELS}
    per_ds_prosst_dual: list[np.ndarray] = []
    per_ds_esm3_dep: dict[str, list[np.ndarray]] = {ESM3_M_NAME: [], ESM3_L_NAME: []}
    per_ds_esm3_add: dict[str, list[np.ndarray]] = {ESM3_M_NAME: [], ESM3_L_NAME: []}

    for ds in EXT12_MAIN_3D:
        fr = frames_d[ds]
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
        is_multi = ds in MULTI_MAIN_3D
        y_parts.append(sp['y'].to_numpy(float)[use])
        cl_parts.append(sp['cluster'].astype(str).to_numpy()[use])
        cid_parts.append(canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use]))

        for m in CLEAN9_MODELS:
            if m == 'ProSST':
                arr_c = np.asarray(fr.preds['prosst'], dtype=float)[:, use]
                arr_a = arr_c
            elif m == 'ProteinMPNN':
                arr_c = np.asarray(fr.preds['pmpnn'], dtype=float)[:, use]
                arr_a = np.asarray(fr.preds.get('pmpnn+', fr.preds['pmpnn']) if is_multi else fr.preds['pmpnn'], dtype=float)[:, use]
            elif m == 'Rosetta':
                arr_c = np.asarray(fr.preds['rosetta'], dtype=float)[:, use]
                arr_a = np.asarray(fr.preds.get('rosetta+', fr.preds['rosetta']) if is_multi else fr.preds['rosetta'], dtype=float)[:, use]
            elif m == 'ThermoMPNN':
                use_sing = (not is_multi) or (ds in ('m1261', 'ptmul'))
                arr_c = _extract_model_seeds(fr, m, singles_only=use_sing, tobit_msr=False)[:, use]
                arr_a = _extract_model_seeds(fr, m, singles_only=True, tobit_msr=False)[:, use]
            else:
                arr_c = _extract_model_seeds(fr, m, singles_only=(not is_multi), tobit_msr=False)[:, use]
                arr_a = _extract_model_seeds(fr, m, singles_only=True, tobit_msr=False)[:, use]
            per_ds_canon[m].append(arr_c)
            per_ds_add[m].append(arr_a)

        ps_d = np.asarray(fr.preds.get('prosst:comb', fr.preds['prosst']) if is_multi else fr.preds['prosst'], dtype=float)[:, use]
        per_ds_prosst_dual.append(ps_d)

        bds = _base_ext_ds(ds)
        for nm in (ESM3_M_NAME, ESM3_L_NAME):
            d_e = load_model_on_frame(fr, bds, nm)
            arr_wt = np.asarray(d_e['wt'], dtype=float)[:, use]
            arr_dp = np.asarray(d_e['dep'] if (is_multi and 'dep' in d_e) else d_e['wt'], dtype=float)[:, use]
            per_ds_esm3_add[nm].append(arr_wt)
            per_ds_esm3_dep[nm].append(arr_dp)

    # Canonical mean-deduplication by canonical_thermo_id (matching Main Fig. 3d)
    meta_df = pd.DataFrame({
        'id': np.concatenate(cid_parts),
        'cluster': np.concatenate(cl_parts),
        'y': np.concatenate(y_parts),
    })

    def _dedup_mat(parts_list: list[np.ndarray]) -> np.ndarray:
        cat = np.concatenate(parts_list, axis=1)
        ns = cat.shape[0]
        tmp = pd.DataFrame({'id': meta_df['id'].to_numpy()})
        for s in range(ns):
            tmp[f's{s}'] = cat[s]
        ded = tmp.groupby('id', sort=False)[[f's{s}' for s in range(ns)]].mean()
        return np.vstack([ded[f's{s}'].to_numpy(float) for s in range(ns)])

    ded_meta = meta_df.groupby('id', sort=False).agg(cluster=('cluster', 'first'), y=('y', 'mean'))
    ref_ext_ids = ded_meta.index
    y_ext = ded_meta['y'].to_numpy(float)
    cl_ext = ded_meta['cluster'].astype(str).to_numpy()
    uniq_cl, cl_idx = np.unique(cl_ext, return_inverse=True)
    n_ext_muts = len(y_ext)
    n_ext_cl = len(uniq_cl)

    ext_canon: dict[str, np.ndarray] = {m: _dedup_mat(per_ds_canon[m]) for m in CLEAN9_MODELS}
    ext_add: dict[str, np.ndarray] = {m: _dedup_mat(per_ds_add[m]) for m in CLEAN9_MODELS}
    ext_prosst_dual = _dedup_mat(per_ds_prosst_dual)
    for nm in (ESM3_M_NAME, ESM3_L_NAME):
        ext_canon[nm] = _dedup_mat(per_ds_esm3_dep[nm])
        ext_add[nm] = _dedup_mat(per_ds_esm3_add[nm])

    # Helper to read external EXT12_MAIN_3D CSV files (ESMC zero-shot & canonical ESMC-MSR) onto ref_ext_ids
    def _read_ext_csv_seed(ext_hits: list[tuple[str, Path]]) -> tuple[np.ndarray, np.ndarray, bool]:
        pa_rows, pd_rows = [], []
        has_multi_ext = True
        for ds, fp in ext_hits:
            fr = frames_d[ds]
            sp = fr.spine
            use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
            is_multi = ds in MULTI_MAIN_3D
            dfp = pd.read_csv(fp, usecols=lambda c: c in ('id', 'wt_lora_pred', 'combined_pred'), low_memory=False)
            mp_wt = dict(zip(dfp['id'].astype(str), dfp['wt_lora_pred'].to_numpy(float)))
            has_cb = ('combined_pred' in dfp.columns) and bool(dfp['combined_pred'].notna().any())
            mp_cb = dict(zip(dfp['id'].astype(str), dfp['combined_pred'].to_numpy(float))) if has_cb else mp_wt
            if is_multi and not has_cb:
                has_multi_ext = False
            ids = sp['id'].astype(str).to_numpy()[use]
            cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
            pa_rows.append(pd.DataFrame({'id': cid, 'p': [mp_wt.get(k, np.nan) for k in ids]}))
            src = mp_cb if (is_multi and has_cb) else mp_wt
            pd_rows.append(pd.DataFrame({'id': cid, 'p': [src.get(k, np.nan) for k in ids]}))
        da = pd.concat(pa_rows, ignore_index=True).groupby('id', sort=False)['p'].mean().reindex(ref_ext_ids).to_numpy(float)
        dd = pd.concat(pd_rows, ignore_index=True).groupby('id', sort=False)['p'].mean().reindex(ref_ext_ids).to_numpy(float)
        return da, dd, has_multi_ext

    # --- 2. Held-out Non-Stability ProteinGym (125 assays: Expr 18, Act 35, Bind 9, Org. fit. 63) ---
    ref_all = PG.pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    clean_pg = mega_heldout_ids('proteingym')
    ns_dms = [d for d in ref_all.index if d in clean_pg and ref_all.loc[d, 'category'] in NONSTAB_CATS]
    ns_cats = ref_all.loc[ns_dms, 'category']
    ns_units = ref_all.loc[ns_dms, 'uniprot'].astype(str) + '|' + ns_cats.astype(str)
    has_multi_ns = {d: PG.assay_has_multi(d)[0] for d in ns_dms}
    n_ns_multi = sum(1 for d in ns_dms if has_multi_ns[d])

    # Rosetta ProteinGym lookup (3-iter Cartesian, / 2.94; singles summed additively on multi-mutants)
    ref_raw = pd.read_csv(PGYM_REF_CSV)
    dms_to_i = {d: i for i, d in enumerate(ref_raw['DMS_id'])}
    ro_df = pd.read_csv(PUBLIC / 'rosetta/raw_narval/proteingym_cartesian_preds_3iter.csv')
    if 'Unnamed: 0' in ro_df.columns:
        ro_df = ro_df.rename(columns={'Unnamed: 0': 'key'})
    elif 'protein' in ro_df.columns:
        ro_df = ro_df.rename(columns={'protein': 'key'})
    ro_df['i'] = ro_df['key'].str.extract(r'^P(\d+)_')[0].astype(int)
    ro_df['pm'] = ro_df['key'].str.split('_', n=1).str[1]
    ro_cols = [f'cartesian_ddg_{sd}' for sd in (1, 2, 3)]
    ro_by_i: dict[int, list[dict[str, float]]] = {}
    for idx_i, grp in ro_df.groupby('i'):
        g_d = grp.drop_duplicates('pm')
        pms = g_d['pm'].astype(str).to_numpy()
        ro_by_i[int(idx_i)] = [
            dict(zip(pms, g_d[c].to_numpy(float) / 2.94)) for c in ro_cols
        ]

    def _map_s(fp: Path, kcol: str, vcol: str, target_s: pd.Series) -> np.ndarray:
        d_f = pd.read_csv(fp, usecols=[kcol, vcol]).drop_duplicates(kcol).set_index(kcol)[vcol]
        return target_s.map(d_f).to_numpy(float)

    def _csv_rho(fp: Path, col: str) -> float:
        if not fp.exists():
            return np.nan
        hdr = set(pd.read_csv(fp, nrows=0).columns)
        if col not in hdr or 'DMS_score' not in hdr:
            return np.nan
        df = pd.read_csv(fp, usecols=['DMS_score', col])
        return float(_safe_rho(df[col].to_numpy(float), df['DMS_score'].to_numpy(float), min_n=3))

    # Per-assay Spearman's rho matrices: (n_seeds, len(ns_dms)) for deployed & additive
    pg_canon: dict[str, np.ndarray] = {}
    pg_add: dict[str, np.ndarray] = {}
    for m in CLEAN9_MODELS:
        ns_m = ext_canon[m].shape[0]
        pg_canon[m] = np.full((ns_m, len(ns_dms)), np.nan, dtype=float)
        pg_add[m] = np.full((ns_m, len(ns_dms)), np.nan, dtype=float)
    pg_prosst_dual = np.full((1, len(ns_dms)), np.nan, dtype=float)
    for nm in (ESM3_M_NAME, ESM3_L_NAME):
        pg_canon[nm] = np.full((1, len(ns_dms)), np.nan, dtype=float)
        pg_add[nm] = np.full((1, len(ns_dms)), np.nan, dtype=float)

    cat_root = MSR_ROOT / 'esm3_zeroshot_catalog'
    esm3_pg_dirs = {
        ESM3_M_NAME: (cat_root / 'esm3-medium-2024-08/proteingym_wt', cat_root / 'esm3-medium-2024-08/proteingym_full_multi'),
        ESM3_L_NAME: (cat_root / 'esm3-large-2024-03/proteingym_wt', cat_root / 'esm3-large-2024-03/proteingym_full_multi'),
    }

    for idx_d, dms in enumerate(ns_dms):
        is_multi = has_multi_ns[dms]
        p_m1 = resolve_family_dir(FINAL_PGYM_WT, 'FINAL_p0_mega') / 's1' / f'{dms}.csv'
        d_ref = pd.read_csv(p_m1, usecols=['mutant', 'mut_type_renumbered', 'DMS_score'])
        mut_s = d_ref['mutant'].astype(str)
        ren_s = d_ref['mut_type_renumbered'].astype(str)
        muts = mut_s.to_numpy(dtype=object)
        y_a = d_ref['DMS_score'].to_numpy(float)
        n_rows = len(d_ref)

        def _align_raw_arr(got) -> np.ndarray | None:
            if got is None:
                return None
            m_src, _, raw_arr = got
            if len(m_src) == n_rows and np.array_equal(m_src, muts):
                return raw_arr
            s_idx = pd.Index(m_src, dtype=object)
            dup = ~s_idx.duplicated(keep='first')
            t_idx = mut_s if pd.Series(m_src[:200]).isin(set(mut_s)).mean() >= pd.Series(m_src[:200]).isin(set(ren_s)).mean() else ren_s
            return np.vstack([
                t_idx.map(pd.Series(raw_arr[s][dup], index=s_idx[dup])).to_numpy(float)
                for s in range(raw_arr.shape[0])
            ])

        # Canonical mega_splits transfer models (deployed + additive)
        for m in ('ESM-MSR', 'ESM-MSR σ=0.5', 'MutateEverything', 'ThermoMPNN', 'SPURS'):
            arr_c = _align_raw_arr(load_mega_pgym_assay_preds(dms, m, force_singles=False))
            arr_a = _align_raw_arr(load_mega_pgym_assay_preds(dms, m, force_singles=True)) if is_multi else arr_c
            if arr_c is not None:
                for s in range(arr_c.shape[0]):
                    pg_canon[m][s, idx_d] = _safe_rho(arr_c[s], y_a, min_n=3)
            if arr_a is not None:
                for s in range(arr_a.shape[0]):
                    pg_add[m][s, idx_d] = _safe_rho(arr_a[s], y_a, min_n=3)

        # ProSST (canonical published WT-view + Dual-view companion)
        v_ps = _map_s(PUBLIC / 'proteingym_published' / f'{dms}.csv', 'mutant', 'ProSST-2048', mut_s)
        r_ps_wt = _safe_rho(v_ps, y_a, min_n=3)
        pg_canon['ProSST'][0, idx_d] = r_ps_wt
        pg_add['ProSST'][0, idx_d] = r_ps_wt
        pm_f = PUBLIC / 'prosst_multi/dual_unmasked/proteingym_multi' / f'{dms}.csv.gz'
        if is_multi and pm_f.exists():
            v_pd = _map_s(pm_f, 'mutant', 'comb_pred', mut_s)
            r_pd = _safe_rho(v_pd, y_a, min_n=3)
            pg_prosst_dual[0, idx_d] = r_pd if np.isfinite(r_pd) else r_ps_wt
        else:
            pg_prosst_dual[0, idx_d] = r_ps_wt

        # ProteinMPNN (3 seeds)
        for s_i, rdir in enumerate(('fast', 'fast_seed1', 'fast_seed2')):
            fp = PUBLIC / 'proteinmpnn/proteingym' / rdir / f'{dms}.csv'
            if fp.exists():
                v_pm = _map_s(fp, 'mutant', 'mpnn_score', mut_s)
                r_pm = _safe_rho(v_pm, y_a, min_n=3)
                pg_canon['ProteinMPNN'][s_i, idx_d] = r_pm
                pg_add['ProteinMPNN'][s_i, idx_d] = r_pm

        # ESM3-small-open (independent-masked true ZS: deployed + additive)
        e3_wt = ESM3_S0_PGYM_WT / f'{dms}.csv'
        e3_cb = ESM3_S0_PGYM_COMB / f'{dms}.csv'
        r_e3_wt = _safe_rho(_map_s(e3_wt, 'mut_type_renumbered', 'wt_lora_pred', ren_s), y_a, min_n=3) if e3_wt.exists() else np.nan
        r_e3_cb = _safe_rho(_map_s(e3_cb, 'mut_type_renumbered', 'combined_pred', ren_s), y_a, min_n=3) if (is_multi and e3_cb.exists()) else r_e3_wt
        pg_add['ESM3-small-open'][0, idx_d] = r_e3_wt
        pg_canon['ESM3-small-open'][0, idx_d] = r_e3_cb if np.isfinite(r_e3_cb) else r_e3_wt

        # Rosetta (singles summed additively on multi-mutant assays, matching Main Fig. 3d)
        idx_i = dms_to_i.get(dms, -1)
        rmaps = ro_by_i.get(idx_i)
        if rmaps is not None:
            for s_i in range(3):
                rmap = rmaps[s_i]
                if not is_multi:
                    v_ro = mut_s.str[1:].map(rmap).to_numpy(float)
                else:
                    v_ro = np.empty(n_rows, dtype=float)
                    for r_i, m_str in enumerate(muts):
                        tot = 0.0
                        ok_m = True
                        for tok in str(m_str).split(':'):
                            val = rmap.get(tok[1:])
                            if val is None:
                                ok_m = False
                                break
                            tot += val
                        v_ro[r_i] = tot if ok_m else np.nan
                r_ro = _safe_rho(v_ro, y_a, min_n=3)
                pg_canon['Rosetta'][s_i, idx_d] = r_ro
                pg_add['Rosetta'][s_i, idx_d] = r_ro

        # Larger zero-shot ESM3 references (ESM3-medium, ESM3-large)
        for nm, (wdir, cdir) in esm3_pg_dirs.items():
            p_wt = wdir / f'{dms}.csv'
            p_cb = cdir / f'{dms}.csv'
            r_wt = _csv_rho(p_wt, 'wt_lora_pred')
            if not np.isfinite(r_wt):
                r_wt = _csv_rho(p_wt, 'esm3_score')
            r_cb = _csv_rho(p_cb, 'combined_pred') if is_multi else r_wt
            pg_add[nm][0, idx_d] = r_wt
            pg_canon[nm][0, idx_d] = r_cb if np.isfinite(r_cb) else r_wt

    # --- 3. Load ESMC-600M & ESMC-6B zero-shot + canonical FINAL_p0_mega_esmc{600m,6b} ---
    def _eval_pgym_esmc_dir(wt_dir: Path, comb_dir: Path | None) -> tuple[np.ndarray, np.ndarray, int, int]:
        arr_wt = np.full(len(ns_dms), np.nan, dtype=float)
        arr_dep = np.full(len(ns_dms), np.nan, dtype=float)
        n_ok, n_cb_ok = 0, 0
        for idx_d, dms in enumerate(ns_dms):
            r_wt = _csv_rho(wt_dir / f'{dms}.csv', 'wt_lora_pred')
            r_dep = r_wt
            if has_multi_ns[dms] and comb_dir is not None:
                r_c = _csv_rho(comb_dir / f'{dms}.csv', 'combined_pred')
                if np.isfinite(r_c):
                    r_dep = r_c
                    n_cb_ok += 1
            if np.isfinite(r_wt):
                arr_wt[idx_d] = r_wt
                arr_dep[idx_d] = r_dep
                n_ok += 1
        return arr_wt, arr_dep, n_ok, n_cb_ok

    esmc_meta: dict[str, dict] = {}
    esmc_specs = [
        ('esmc-600m-true-zs', 'ESMC-600M', 'FINAL_p0_mega_esmc600m', 'ESMC-600M-MSR'),
        ('esmc-6b-true-zs', 'ESMC-6B', 'FINAL_p0_mega_esmc6b', 'ESMC-6B-MSR'),
    ]
    for zs_folder, zs_name, ft_fam, ft_name in esmc_specs:
        # 3a. Independent-masked true zero-shot ESMC backbone
        zs_dir = cat_root / zs_folder / 'independent'
        ext_files = [(ds, zs_dir / 'external' / f'{_base_ext_ds(ds)}.csv') for ds in EXT12_MAIN_3D]
        if all(p.exists() for _, p in ext_files) and (zs_dir / 'proteingym_wt').is_dir():
            da, dd, has_multi_ext = _read_ext_csv_seed(ext_files)
            cb_dir = (zs_dir / 'proteingym_multi') if (zs_dir / 'proteingym_multi').is_dir() else None
            aw, ad, n_pg_ok, n_cb_ok = _eval_pgym_esmc_dir(zs_dir / 'proteingym_wt', cb_dir)
            ext_add[zs_name] = da[None, :]
            ext_canon[zs_name] = dd[None, :]
            pg_add[zs_name] = aw[None, :]
            pg_canon[zs_name] = ad[None, :]
            esmc_meta[zs_name] = dict(
                is_zs=True, is_wt_only=(not has_multi_ext and n_cb_ok == 0),
                seeds=[1], n_pg=n_pg_ok, n_pg_multi=n_cb_ok, n_ns_multi=n_ns_multi,
            )

        # 3b. Canonical mega_splits fine-tuned ESMC-MSR checkpoints at σ ∈ {0.5, 1.0}
        from msr_analysis.paths import resolve_bench_family_dir, resolve_family_dir
        for sg in ('0.5', '1.0'):
            pg_wt_base = resolve_family_dir(MSR_ROOT / ('final_pgym_wt' if sg == '1.0' else f'final_pgym_wt_sigma{sg}'), ft_fam)
            pg_cb_base = resolve_family_dir(MSR_ROOT / ('final_pgym_comb' if sg == '1.0' else f'final_pgym_comb_sigma{sg}'), ft_fam)
            seed_add_ext, seed_dep_ext, seed_wt_pg, seed_dep_pg = [], [], [], []
            seeds_used, n_pg_list, n_cb_list = [], [], []
            any_multi_ext = False
            for s in (1, 2, 3):
                ext_hits = []
                ok_ext = True
                for ds in EXT12_MAIN_3D:
                    bdir = resolve_bench_family_dir(runner_folder(_base_ext_ds(ds)), ft_fam, s)
                    hits = sorted(bdir.glob(f'best.ckpt_sigma{sg}_*predictions*.csv'), key=lambda p: 'skip_reverse' in p.name) if bdir.exists() else []
                    if not hits:
                        ok_ext = False
                        break
                    ext_hits.append((ds, hits[0]))
                wt_dir = pg_wt_base / f's{s}'
                n_wt_have = sum(1 for dms in ns_dms if (wt_dir / f'{dms}.csv').exists()) if wt_dir.exists() else 0
                if not (ok_ext and n_wt_have >= 120):
                    continue
                cb_dir = (pg_cb_base / f's{s}') if (pg_cb_base / f's{s}').exists() else None
                da, dd, has_me = _read_ext_csv_seed(ext_hits)
                aw, ad, n_ok, n_cb_ok = _eval_pgym_esmc_dir(wt_dir, cb_dir)
                any_multi_ext = any_multi_ext or has_me
                seed_add_ext.append(da)
                seed_dep_ext.append(dd)
                seed_wt_pg.append(aw)
                seed_dep_pg.append(ad)
                seeds_used.append(s)
                n_pg_list.append(n_ok)
                n_cb_list.append(n_cb_ok)

            if not seeds_used:
                continue
            key = ft_name if sg == '1.0' else f'{ft_name} σ={sg}'
            ext_add[key] = np.vstack(seed_add_ext)
            ext_canon[key] = np.vstack(seed_dep_ext)
            pg_add[key] = np.vstack(seed_wt_pg)
            pg_canon[key] = np.vstack(seed_dep_pg)
            esmc_meta[key] = dict(
                is_zs=False,
                is_wt_only=(not any_multi_ext and max(n_cb_list) == 0),
                seeds=seeds_used,
                n_pg=min(n_pg_list),
                n_pg_multi=min(n_cb_list),
                n_pg_multi_by_seed=list(n_cb_list),
                n_ns_multi=n_ns_multi,
            )

    # --- 4. Joint [cluster x seed] and category-stratified [(UniProt, Category) x seed] bootstrap ---
    all_keys = list(CLEAN9_MODELS) + [ESM3_M_NAME, ESM3_L_NAME] + list(esmc_meta.keys())

    # Pre-draw shared cluster counts & PGym category-unit indices so paired transfer-only p_IUT is exact
    rng_ext = np.random.default_rng(101)
    cl_counts = rng_ext.multinomial(n_ext_cl, np.full(n_ext_cl, 1.0 / n_ext_cl), size=B)
    seed_w_ext_by_ns: dict[int, np.ndarray] = {}
    for ns_k in {ext_canon[k].shape[0] for k in all_keys}:
        if ns_k == 1:
            seed_w_ext_by_ns[1] = np.ones((B, 1), dtype=float)
        else:
            seed_w_ext_by_ns[ns_k] = rng_ext.multinomial(ns_k, np.full(ns_k, 1.0 / ns_k), size=B) / float(ns_k)

    # Precompute weighted y ranks ONCE per bootstrap draw b for fast vectorized EXT12 bootstrap
    ext_boot_reps: dict[str, np.ndarray] = {k: np.empty(B, dtype=float) for k in all_keys}
    for b in range(B):
        wt_row = cl_counts[b][cl_idx].astype(float)
        pos = wt_row > 0
        yp = y_ext[pos]
        wp = wt_row[pos]
        order_y = np.argsort(yp, kind='mergesort')
        sy, sw = yp[order_y], wp[order_y]
        n_p = len(sy)
        chg = np.empty(n_p, dtype=bool)
        chg[0] = True
        chg[1:] = sy[1:] != sy[:-1]
        starts = np.flatnonzero(chg)
        ends = np.r_[starts[1:], n_p]
        csum = np.r_[0.0, np.cumsum(sw)]
        ry_p = np.empty(n_p, dtype=float)
        ry_p[order_y] = np.repeat(0.5 * (csum[starts] + csum[ends]), ends - starts)

        for k in all_keys:
            P_e = ext_canon[k]
            ns_k = P_e.shape[0]
            if ns_k == 1:
                ext_boot_reps[k][b] = _weighted_spearman_fast(P_e[0, pos], ry_p, yp, wp)
            else:
                sw_b = seed_w_ext_by_ns[ns_k][b]
                rs = np.array([_weighted_spearman_fast(P_e[s, pos], ry_p, yp, wp) if sw_b[s] > 0 else 0.0 for s in range(ns_k)])
                ext_boot_reps[k][b] = float(np.dot(sw_b, rs))

    # Pre-group PGym units per category (fixed ordering across all models for paired p_IUT)
    dms_to_idx = {d: i for i, d in enumerate(ns_dms)}
    cat_unit_idxs: dict[str, list[np.ndarray]] = {}
    cat_draws: dict[str, np.ndarray] = {}
    rng_pg = np.random.default_rng(202)
    for cat in NONSTAB_CATS:
        u_map: dict[str, list[int]] = {}
        for dms in ns_dms:
            if ns_cats.loc[dms] == cat:
                u_map.setdefault(str(ns_units.loc[dms]), []).append(dms_to_idx[dms])
        u_list = [np.asarray(v, dtype=int) for v in u_map.values()]
        cat_unit_idxs[cat] = u_list
        cat_draws[cat] = rng_pg.integers(0, len(u_list), size=(B, len(u_list)))
    seed_w_pg_by_ns: dict[int, np.ndarray] = {}
    for ns_k in {pg_canon[k].shape[0] for k in all_keys}:
        if ns_k == 1:
            seed_w_pg_by_ns[1] = np.ones((B, 1), dtype=float)
        else:
            seed_w_pg_by_ns[ns_k] = rng_pg.multinomial(ns_k, np.full(ns_k, 1.0 / ns_k), size=B) / float(ns_k)

    def _pg_macro_and_boot(pa_mat: np.ndarray, need_boot: bool = True) -> tuple[float, np.ndarray | None]:
        ns_k = pa_mat.shape[0]
        per_cat_u: dict[str, np.ndarray] = {}
        cat_pts = []
        for cat in NONSTAB_CATS:
            u_rows = []
            for idxs in cat_unit_idxs[cat]:
                sub = pa_mat[:, idxs]
                # Unit mean per seed (NaN if unit missing for all assays)
                u_r = np.array([float(np.nanmean(sub[s])) if np.isfinite(sub[s]).any() else np.nan for s in range(ns_k)])
                u_rows.append(u_r)
            u_arr = np.asarray(u_rows, dtype=float)  # (n_u, ns_k)
            per_cat_u[cat] = u_arr
            seed_means = np.array([float(np.nanmean(u_arr[:, s])) if np.isfinite(u_arr[:, s]).any() else np.nan for s in range(ns_k)])
            cat_pts.append(float(np.nanmean(seed_means)))
        y_pt = float(np.mean(cat_pts))
        if not need_boot:
            return y_pt, None
        yb = np.zeros(B, dtype=float)
        sw_mat = seed_w_pg_by_ns[ns_k]
        for cat in NONSTAB_CATS:
            u_arr = per_cat_u[cat]
            sampled = u_arr[cat_draws[cat]]  # (B, n_u, ns_k)
            # nanmean over n_u per (b, s)
            cm = np.nanmean(sampled, axis=1)
            yb += np.sum(cm * sw_mat, axis=1) / len(NONSTAB_CATS)
        return y_pt, yb

    pg_boot_reps: dict[str, np.ndarray] = {}
    singles: dict[str, dict] = {}
    for k in all_keys:
        P_c = ext_canon[k]
        P_a = ext_add[k]
        x_pt = float(np.nanmean([_safe_rho(P_c[s], y_ext, min_n=5) for s in range(P_c.shape[0])]))
        x_add = float(np.nanmean([_safe_rho(P_a[s], y_ext, min_n=5) for s in range(P_a.shape[0])]))
        x_lo, x_hi = ci(ext_boot_reps[k])

        y_pt, yb = _pg_macro_and_boot(pg_canon[k], need_boot=True)
        y_add, _ = _pg_macro_and_boot(pg_add[k], need_boot=False)
        assert yb is not None
        pg_boot_reps[k] = yb
        y_lo, y_hi = ci(yb)

        n_pg_have = int(np.isfinite(pg_canon[k]).any(axis=0).sum())
        em = esmc_meta.get(k, {})
        singles[k] = dict(
            x=x_pt, x_lo=float(x_lo), x_hi=float(x_hi), x_add=x_add,
            y=y_pt, y_lo=float(y_lo), y_hi=float(y_hi), y_add=y_add,
            n_seeds=int(P_c.shape[0]),
            seeds=list(em.get('seeds', list(range(1, P_c.shape[0] + 1)))),
            n_pg=int(em.get('n_pg', n_pg_have)),
            n_pg_multi=int(em.get('n_pg_multi', n_ns_multi)),
            is_zs=bool(em.get('is_zs', k in ('ProSST', 'ProteinMPNN', 'ESM3-small-open', ESM3_M_NAME, ESM3_L_NAME))),
            is_wt_only=bool(em.get('is_wt_only', False)),
        )

    # ProSST Dual-view companion point (matching Main Fig. 3d)
    prosst_dual_x = float(_safe_rho(ext_prosst_dual[0], y_ext, min_n=5))
    prosst_dual_y, _ = _pg_macro_and_boot(pg_prosst_dual, need_boot=False)

    # Transfer-only Berger p_IUT (canonical ESM-MSR vs MutateEverything, ThermoMPNN, SPURS)
    transfer_comps = ('MutateEverything', 'ThermoMPNN', 'SPURS')
    piut_thermo = _paired_iut_from_reps(ext_boot_reps, list(transfer_comps), target='ESM-MSR')
    piut_func = _paired_iut_from_reps(pg_boot_reps, list(transfer_comps), target='ESM-MSR')
    piut_detail = dict(
        thermo=float(piut_thermo),
        func=float(piut_func),
        thermo_by_comp={c: _paired_iut_from_reps(ext_boot_reps, [c], target='ESM-MSR') for c in transfer_comps},
        func_by_comp={c: _paired_iut_from_reps(pg_boot_reps, [c], target='ESM-MSR') for c in transfer_comps},
    )

    # Single-model Pareto pool (all plotted complete-assay single models; excludes partial-assay ESM3-medium/large)
    pf_pool = [k for k in all_keys if k not in (ESM3_M_NAME, ESM3_L_NAME)]
    pf_xs = np.array([singles[k]['x'] for k in pf_pool], dtype=float)
    pf_ys = np.array([singles[k]['y'] for k in pf_pool], dtype=float)
    pf_mask = _pareto_mask_2d(pf_xs, pf_ys)
    pf_keys = [k for k, keep in zip(pf_pool, pf_mask) if keep]
    for k in all_keys:
        singles[k]['is_pareto'] = k in pf_keys

    print('\n[mega_fig3:Panel d] Single-model coordinates (canonical EXT12 vs 125 non-stab PGym):')
    for k in all_keys:
        s = singles[k]
        tag = ' *PARETO*' if s['is_pareto'] else ''
        print(
            f'  {k:20s}  x={s["x"]:.4f} [{s["x_lo"]:.4f},{s["x_hi"]:.4f}] (add={s["x_add"]:.4f})  '
            f'y={s["y"]:.4f} [{s["y_lo"]:.4f},{s["y_hi"]:.4f}] (add={s["y_add"]:.4f})  '
            f'seeds={s["seeds"]}  n_pg={s["n_pg"]}/{len(ns_dms)}{tag}'
        )
    print(f'  ProSST Dual-view      x={prosst_dual_x:.4f}  y={prosst_dual_y:.4f}')
    print(f'  Transfer-only p_IUT:  Thermo={piut_thermo:.4f} ({piut_detail["thermo_by_comp"]})  Func={piut_func:.4f} ({piut_detail["func_by_comp"]})\n')

    cat_counts = {c: int((ns_cats == c).sum()) for c in NONSTAB_CATS}
    return dict(
        singles=singles,
        all_keys=all_keys,
        pf_pool=pf_pool,
        pf_keys=pf_keys,
        prosst_dual=(prosst_dual_x, prosst_dual_y),
        piut=piut_detail,
        n_ext_muts=n_ext_muts,
        n_ext_cl=n_ext_cl,
        n_ns_dms=len(ns_dms),
        n_ns_multi=n_ns_multi,
        cat_counts=cat_counts,
    )


# ----------------------------------------------------------------------------------------------
# Drawing helpers & Figure 3 assembly
# ----------------------------------------------------------------------------------------------
def _draw_panel_c_mega(ax, t_c: pd.DataFrame, p_c: pd.DataFrame) -> None:
    """Draw Panel c: 5-category Δρ (σ = 0 → 0.5 → 1.0) for canonical FINAL_p0_mega."""
    cats = list(ALL5_CATS)
    short_hdr = {
        'Stability': 'Stability',
        'Expression': 'Expression',
        'Activity': 'Activity',
        'Binding': 'Binding',
        'OrganismalFitness': 'Org. fitness',
    }
    rng = np.random.default_rng(13)
    ax.axhline(0.0, color='#333333', lw=1.0, zorder=2)
    ax.grid(axis='y', color=style.GRID, lw=0.6, zorder=0)

    for i, cat in enumerate(cats):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color='#000000', alpha=0.045, lw=0, zorder=0)
        sub = t_c[t_c['category'] == cat]
        col = M.CATEGORY_COLOR[cat]
        sub_clean = sub[~sub['homologous']]
        sub_hom = sub[sub['homologous']]
        x0, x05, x1 = i - 0.30, i - 0.02, i + 0.26

        # Homologous assays (grey trajectories + x marks)
        for v05, v1 in zip(sub_hom['delta_s05'].to_numpy(float), sub_hom['delta_s1'].to_numpy(float)):
            xs_p = [x0]
            ys_p = [0.0]
            if np.isfinite(v05):
                xs_p.append(x05); ys_p.append(v05)
            if np.isfinite(v1):
                xs_p.append(x1); ys_p.append(v1)
            if len(xs_p) > 1:
                ax.plot(xs_p, ys_p, color='#aaaaaa', lw=0.45, alpha=0.35, zorder=2)
        for xp, col_n in ((x05, 'delta_s05'), (x1, 'delta_s1')):
            vals_h = sub_hom[col_n].dropna().to_numpy(float)
            if len(vals_h):
                ax.scatter(
                    np.full(len(vals_h), xp) + rng.uniform(-0.035, 0.035, len(vals_h)), vals_h,
                    marker='x', s=13, color='#999999', lw=0.75, alpha=0.62, zorder=3,
                )

        # Held-out assays (colored trajectories + dots + IQR boxes + median/mean bars)
        for v05, v1 in zip(sub_clean['delta_s05'].to_numpy(float), sub_clean['delta_s1'].to_numpy(float)):
            xs_p = [x0]
            ys_p = [0.0]
            if np.isfinite(v05):
                xs_p.append(x05); ys_p.append(v05)
            if np.isfinite(v1):
                xs_p.append(x1); ys_p.append(v1)
            if len(xs_p) > 1:
                ax.plot(xs_p, ys_p, color=col, lw=0.55, alpha=0.32, zorder=3)
        for xp, col_n, mn_col in ((x05, 'delta_s05', 'mean_delta_s05'), (x1, 'delta_s1', 'mean_delta')):
            vals_c = sub_clean[col_n].dropna().to_numpy(float)
            if len(vals_c):
                ax.scatter(
                    np.full(len(vals_c), xp) + rng.uniform(-0.04, 0.04, len(vals_c)), vals_c,
                    s=13, color=col, alpha=0.75, edgecolors='none', zorder=4,
                )
                q25, med, q75 = np.percentile(vals_c, [25, 50, 75])
                ax.add_patch(plt.Rectangle((xp - 0.105, q25), 0.21, max(q75 - q25, 1e-4), fc=col, alpha=0.25, ec='none', zorder=4.5))
                ax.plot([xp - 0.105, xp + 0.105], [med, med], color='#111111', lw=2.0, zorder=5)
                mn_u = float(p_c.loc[cat, mn_col])
                if np.isfinite(mn_u):
                    ax.plot([xp - 0.095, xp + 0.095], [mn_u, mn_u], color='#111111', lw=1.0, ls='--', zorder=5.2)

        n_k = int(p_c.loc[cat, 'n_kept'])
        n_t = int(p_c.loc[cat, 'n_total'])
        hdr_txt = f'{short_hdr[cat]}\n({n_k} of {n_t})' if n_k < n_t else f'{short_hdr[cat]}\n({n_k})'
        ax.text(i, 1.025, hdr_txt, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=12.4, fontweight='bold', color='#111111', linespacing=0.95)

    ax.set_xlim(-0.5, len(cats) - 0.5)
    ax.set_ylim(-0.50, 0.52)
    # Ensure per-sigma Holm-Bonferroni (m = 5 categories per fixed sigma) even when rendering from cache
    p_holm_05_map = pd.Series(np.asarray(holm(p_c['p_two_s05']), dtype=float), index=p_c.index)
    p_holm_10_map = pd.Series(np.asarray(holm(p_c['p_two']), dtype=float), index=p_c.index)
    xticks, xlabels = [], []
    for i, cat in enumerate(cats):
        xticks.extend([i - 0.30, i - 0.02, i + 0.26])
        star05 = _p_to_stars(float(p_holm_05_map.loc[cat]))
        star1 = _p_to_stars(float(p_holm_10_map.loc[cat]))
        xlabels.extend(['0', f'0.5\n{star05}', f'1\n{star1}'])
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=10.4)
    ax.set_ylabel('Δρ versus ESM3-small-open', fontsize=14.6)
    ax.set_xlabel('σ (LoRA scale; Holm per σ: * p<0.05, ** <1e-2, *** <1e-3, **** <1e-4, ns ≥0.05)', fontsize=10.4, labelpad=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _draw_panel_d_mega(ax, pd_data: dict) -> None:
    """Draw Panel d: Single-model External Thermostability (12 held-out ΔΔG sets) vs.
    Non-Stability ProteinGym (125 held-out assays) Pareto frontier mirroring Main Figure 3d
    (no 2-way ensembles; includes ESM3-medium/large, ESMC-600M/6B zero-shot, and canonical
    ESMC-600M-MSR / ESMC-6B-MSR at σ = 0.5 and 1.0, plus additive counterparts and transfer p_IUT).
    """
    singles = pd_data['singles']
    all_keys = pd_data['all_keys']
    pf_pool = pd_data['pf_pool']
    pf_keys = set(pd_data['pf_keys'])
    prosst_dual_x, prosst_dual_y = pd_data['prosst_dual']
    piut = pd_data['piut']
    n_ns_dms = int(pd_data['n_ns_dms'])

    def _d_color(key: str) -> str:
        if key == 'ESM3-small-open':
            return '#7f8c8d'
        if key == ESM3_M_NAME:
            return '#666666'
        if key == ESM3_L_NAME:
            return '#4d4d4d'
        if key.startswith('ESMC-6B'):
            return '#ad1457' if key == 'ESMC-6B' else '#880e4f'
        if key.startswith('ESMC'):
            return '#c48f00' if key == 'ESMC-600M' else '#b57f00'
        return M.BY_NAME[key].color

    def _d_lbl_color(key: str) -> str:
        if key == 'ESM3-small-open':
            return '#666666'
        if key == ESM3_M_NAME:
            return '#555555'
        if key == ESM3_L_NAME:
            return '#444444'
        if key.startswith('ESMC-6B'):
            return '#880e4f'
        if key.startswith('ESMC'):
            return '#9a6b00'
        if key == 'ESM-MSR σ=0.5':
            return '#333333'
        if key == 'ESM-MSR':
            return '#000000'
        return M.BY_NAME[key].color

    def _d_marker(key: str) -> str:
        if key == 'Rosetta':
            return 'o'
        if key in ('ProSST', 'ProteinMPNN', 'ESM3-small-open', ESM3_M_NAME, ESM3_L_NAME, 'ESMC-600M', 'ESMC-6B'):
            return '^'
        return 's'

    ax.grid(color=style.GRID, lw=0.6, zorder=0)

    # Dynamic bounds with generous breathing room mirroring Main Fig. 3d
    xs_pts = [singles[k]['x'] for k in all_keys] + [singles[k]['x_add'] for k in all_keys] + [prosst_dual_x]
    ys_pts = [singles[k]['y'] for k in all_keys] + [singles[k]['y_add'] for k in all_keys] + [prosst_dual_y]
    xlim_vals = (min(0.242, min(xs_pts) - 0.045), max(0.744, max(xs_pts) + 0.063))
    ylim_vals = (min(0.242, min(ys_pts) - 0.036), max(0.515, max(ys_pts) + 0.055))
    x_span = xlim_vals[1] - xlim_vals[0]
    y_span = ylim_vals[1] - ylim_vals[0]

    # 1. Single-model Pareto staircase (red dashed, mirroring Main Fig. 3d)
    pf_xs = np.array([singles[k]['x'] for k in pf_pool if k in pf_keys], dtype=float)
    pf_ys = np.array([singles[k]['y'] for k in pf_pool if k in pf_keys], dtype=float)
    if len(pf_xs) >= 2:
        sx_s, sy_s = _staircase_2d(pf_xs, pf_ys)
        sx_plot = [x + 0.0020 for x in sx_s]
        sy_plot = [y + 0.0015 for y in sy_s]
        ax.plot(sx_plot, sy_plot, color='#c0392b', lw=1.55, ls='--', dashes=(5, 3), alpha=0.88, zorder=7.8)

    # 2. Plot every single model: capless 95% CI crosshairs + filled/hollow companion pairs
    canon_coords: dict[str, tuple[float, float]] = {}
    add_coords: dict[str, tuple[float, float]] = {}
    for key in all_keys:
        s = singles[key]
        xv, yv = float(s['x']), float(s['y'])
        xa, ya = float(s['x_add']), float(s['y_add'])
        is_wt_only = bool(s.get('is_wt_only', False))
        col = _d_color(key)
        mk = _d_marker(key)
        is_pf = key in pf_keys
        sz = 104 if (is_pf or mk == '^') else 86
        is_hi_err = is_pf or key.startswith('ESM-MSR')

        canon_coords[key] = (xv, yv)
        add_coords[key] = (xa, ya)

        # Capless 95% joint bootstrap CI crosshairs on canonical marker
        ax.errorbar(
            xv, yv,
            xerr=[[max(0.0, xv - s['x_lo'])], [max(0.0, s['x_hi'] - xv)]],
            yerr=[[max(0.0, yv - s['y_lo'])], [max(0.0, s['y_hi'] - yv)]],
            fmt='none', ecolor=col,
            elinewidth=1.65 if is_hi_err else 1.25,
            alpha=0.52 if is_hi_err else 0.34,
            capsize=0, zorder=7.0,
        )

        if key == 'ProSST':
            # Canonical ProSST hollow WT-view + filled Dual-view companion (matching Main Fig. 3d)
            d_norm = float(np.hypot((prosst_dual_x - xv) / x_span, (prosst_dual_y - yv) / y_span))
            if d_norm >= 0.0135:
                ax.plot([xv, prosst_dual_x], [yv, prosst_dual_y], color=col, lw=1.35, ls='-', alpha=0.80, zorder=7.5)
            ax.scatter(
                prosst_dual_x, prosst_dual_y, s=sz, marker=mk, facecolor=col,
                edgecolor='#ffffff', linewidth=0.70, alpha=0.92, zorder=8.8,
            )
            ax.scatter(
                xv, yv, s=sz, marker=mk, facecolor='white',
                edgecolor=col, linewidth=1.90 if is_pf else 1.75, alpha=0.95,
                zorder=9.5 if is_pf else 9.0,
            )
            continue

        if is_wt_only:
            ax.scatter(
                xa, ya, s=sz, marker=mk, facecolor='white',
                edgecolor=col, linewidth=1.90 if is_pf else 1.75, alpha=0.95,
                zorder=9.5 if is_pf else 9.1,
            )
            continue

        # Additive (hollow) counterpart + connector line when visually separated
        d_norm = float(np.hypot((xv - xa) / x_span, (yv - ya) / y_span))
        if d_norm >= 0.0135:
            ax.plot([xa, xv], [ya, yv], color=col, lw=1.35, ls='-', alpha=0.80, zorder=7.5)
        ax.scatter(
            xa, ya, s=sz, marker=mk, facecolor='white',
            edgecolor=col, linewidth=1.75, alpha=0.95, zorder=8.2,
        )
        ax.scatter(
            xv, yv, s=sz, marker=mk, facecolor=col,
            edgecolor='#222222' if (is_pf and key != 'ESM-MSR') else '#ffffff',
            linewidth=0.95 if is_pf else 0.70, alpha=0.96 if is_pf else 0.92,
            zorder=9.5 if is_pf else 9.0,
        )

    # 3. Crisp non-overlapping annotations (mirroring Main Fig. 3d conventions)
    def _lbl_text(key: str) -> str:
        s = singles[key]
        if key == 'ProSST':
            return 'ProSST (K=2048)'
        if key in (ESM3_M_NAME, ESM3_L_NAME):
            return f'{key}\n({s["n_pg"]}/{n_ns_dms})'
        if key == 'MutateEverything':
            return 'Mutate Everything'
        if key == 'Rosetta':
            return 'Rosetta Cartesian ΔΔG\n(non-stability: additive singles)'
        if key == 'ESM-MSR σ=0.5':
            return 'ESM-MSR\nσ = 0.5'
        if key == 'ESMC-600M-MSR σ=0.5':
            return 'ESMC-600M-MSR\nσ = 0.5'
        if key == 'ESMC-6B-MSR σ=0.5':
            n_s = len(s['seeds'])
            suffix = f'({n_s}/3 seeds; PGym WT)' if s.get('n_pg_multi', 0) == 0 else f'({n_s}/3 seeds)'
            return f'ESMC-6B-MSR σ = 0.5\n{suffix}' if n_s < 3 else 'ESMC-6B-MSR\nσ = 0.5'
        if key == 'ESMC-6B-MSR':
            n_s = len(s['seeds'])
            return f'ESMC-6B-MSR\n({n_s}/3 seeds)' if n_s < 3 else 'ESMC-6B-MSR'
        return key

    # Relative offsets (dx, dy) in data units tuned cleanly for canonical coordinates
    label_specs = {
        'ProSST':              ((-0.028, +0.022), 'right',  'bottom', 'bold'),
        ESM3_L_NAME:           ((-0.016, +0.024), 'center', 'bottom', 'semibold'),
        ESM3_M_NAME:           ((+0.038, -0.014), 'left',   'center', 'semibold'),
        'ESM3-small-open':     ((-0.034, +0.012), 'right',  'bottom', 'semibold'),
        'ESMC-6B':             ((-0.014, +0.024), 'right',  'bottom', 'semibold'),
        'ESMC-600M':           ((+0.012, -0.024), 'left',   'top',    'semibold'),
        'ESMC-600M-MSR σ=0.5': ((+0.018, -0.022), 'left',   'top',    'semibold'),
        'ESMC-600M-MSR':       ((-0.004, +0.019), 'center', 'bottom', 'bold'),
        'ESMC-6B-MSR σ=0.5':   ((+0.014, +0.030), 'center', 'bottom', 'bold'),
        'ESMC-6B-MSR':         ((+0.014, +0.018), 'left',   'bottom', 'bold'),
        'ESM-MSR σ=0.5':       ((+0.012, +0.022), 'left',   'bottom', 'bold'),
        'ESM-MSR':             ((+0.012, +0.022), 'left',   'bottom', 'bold'),
        'MutateEverything':    ((+0.014, -0.022), 'left',   'top',    'semibold'),
        'SPURS':               ((+0.022, +0.013), 'left',   'bottom', 'semibold'),
        'ThermoMPNN':          ((+0.016, -0.018), 'left',   'top',    'semibold'),
        'ProteinMPNN':         ((+0.014, -0.018), 'left',   'top',    'semibold'),
        'Rosetta':             ((+0.018, -0.014), 'left',   'top',    'semibold'),
    }
    for key in all_keys:
        if key not in canon_coords:
            continue
        xv, yv = add_coords[key] if key in ('ProSST', 'ESM3-small-open') else canon_coords[key]
        (dx, dy), ha, va, fw = label_specs.get(key, ((+0.014, +0.014), 'left', 'bottom', 'semibold'))
        col_t = _d_lbl_color(key)
        ax.annotate(
            _lbl_text(key), (xv, yv), xytext=(xv + dx, yv + dy), textcoords='data',
            fontsize=11.0, fontweight=fw, color=col_t, ha=ha, va=va,
            arrowprops=dict(arrowstyle='-', color='#555555', lw=0.78, shrinkA=1.5, shrinkB=5.4),
            bbox=dict(fc='white', ec='none', alpha=0.84, pad=0.35),
            zorder=12,
        )

    # 4. Transfer-only p_IUT callouts (top-right, mirroring Main Fig. 3d)
    def _fmt_p_tr(p: float) -> str:
        if p <= 1.5e-4:
            return '<10^{-4}'
        if p < 0.01:
            return f'={p:.4f}'
        if p < 0.10:
            return f'={p:.3f}'
        return f'={p:.2f}'

    ax.text(
        0.990, 0.972,
        (
            "ESM-MSR vs. transfer models\n"
            rf"Thermostability: $p_{{\mathrm{{IUT}}}}{_fmt_p_tr(piut['thermo'])}$" + "\n"
            rf"Function: $p_{{\mathrm{{IUT}}}}{_fmt_p_tr(piut['func'])}$"
        ),
        transform=ax.transAxes, ha='right', va='top',
        fontsize=12.0, fontweight='semibold', color='#111111', linespacing=1.28,
        zorder=14,
    )

    # 5. Legend & axes (mirroring Main Fig. 3d)
    handles = [
        Line2D([0], [0], color='#c0392b', lw=1.55, ls='--', alpha=0.88, label=f'Single-model Pareto ({len(pf_keys)}/{len(pf_pool)})'),
        Line2D([0], [0], color='#555555', lw=1.45, ls='-', alpha=0.45, label='95% CI on canonical markers'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#444444', markeredgecolor='#444444', markeredgewidth=1.0, markersize=7.2, label='Filled: singles + multi models'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='white', markeredgecolor='#444444', markeredgewidth=1.5, markersize=7.2, label='Hollow: additive (WT / singles)'),
        Line2D([0], [0], marker='', ls='none', color='none', label='▲ Zero-shot · ■ Transfer · ● Sup.'),
    ]
    ax.legend(
        handles=handles, loc='lower left', ncol=2, frameon=True,
        facecolor='white', edgecolor='#cccccc', framealpha=0.96,
        fontsize=10.6, handlelength=1.4, columnspacing=1.0, handletextpad=0.35, borderpad=0.36, labelspacing=0.28,
    )

    cc = pd_data['cat_counts']
    ax.set_xlabel(f"Held-out external thermostability: pooled Spearman's ρ (12 ΔΔG sets, n = {pd_data['n_ext_muts']:,})", fontsize=14.6)
    ax.set_ylabel(
        f"Held-out non-stability ProteinGym: macro Spearman's ρ\n"
        f"(Expr. [{cc['Expression']}], Act. [{cc['Activity']}], Bind. [{cc['Binding']}], Org. fit. [{cc['OrganismalFitness']}])",
        fontsize=13.8,
    )
    ax.set_xlim(*xlim_vals)
    ax.set_ylim(*ylim_vals)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def build_mega_splits_fig3(B: int = 1000, from_cache: bool = False, reuse_bc: bool = False, reuse_bcd: bool = False) -> Path:
    import pickle
    from msr_analysis.paths import CACHE, MSR_ROOT, atomic_pickle_dump

    cache_p = CACHE / f'_mega_splits_fig3_B{B}.pkl'
    legacy_cache_p = MSR_ROOT / 'repo' / 'analysis' / 'cache' / f'_mega_splits_fig3_B{B}.pkl'
    if from_cache and cache_p.exists():
        print(f'[mega_fig3] Loading cached B={B} data from {cache_p}...')
        with open(cache_p, 'rb') as fh:
            bundle = pickle.load(fh)
        th = bundle['th']
        ext8_counts = bundle['ext8_counts']
        pb = bundle['pb']
        t_c = bundle['t_c']
        p_c = bundle['p_c']
        pd_data = bundle['pd_data']
    else:
        print(f'[mega_fig3] Computing Panel a (exact 8 Main Fig. 3a sets held-out vs mega_splits train+val, 11 models, B={B})...')
        th, ext8_counts, frames_clean = compute_panel_a(B=B)

        bc_src = cache_p if cache_p.exists() else (legacy_cache_p if legacy_cache_p.exists() else None)
        if reuse_bcd and bc_src is not None:
            print(f'[mega_fig3] Reusing cached Panels b, c, & d (B={B}) from {bc_src}...')
            with open(bc_src, 'rb') as fh:
                b_old = pickle.load(fh)
            pb, t_c, p_c, pd_data = b_old['pb'], b_old['t_c'], b_old['p_c'], b_old['pd_data']
        elif reuse_bc and bc_src is not None:
            print(f'[mega_fig3] Reusing cached Panels b & c (B={B}) from {bc_src}...')
            with open(bc_src, 'rb') as fh:
                b_old = pickle.load(fh)
            pb, t_c, p_c = b_old['pb'], b_old['t_c'], b_old['p_c']
            print(f'[mega_fig3] Computing Panel d (12 clean ΔΔG sets vs Non-Stab PGym 2-way Pareto, B={B})...')
            pd_data = compute_panel_d(frames_clean, B=B)
        else:
            print(f'[mega_fig3] Computing Panel b & c (OOD held-out vs mega_splits train+val, B={B})...')
            pb, t_c, p_c, _ = compute_panel_b_and_c(B=B)
            print(f'[mega_fig3] Computing Panel d (12 clean ΔΔG sets vs Non-Stab PGym 2-way Pareto, B={B})...')
            pd_data = compute_panel_d(frames_clean, B=B)

        atomic_pickle_dump(
            dict(th=th, ext8_counts=ext8_counts, pb=pb, t_c=t_c, p_c=p_c, pd_data=pd_data),
            cache_p,
        )
        print(f'[mega_fig3] Cached B={B} bundle to {cache_p}')

    # Save summary source data CSVs
    supp_dir = results_dir('supplementary_figs')
    src_dir = supp_dir / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(th['S'], src_dir / '_mega_splits_fig3a_thermo_heldout.csv', index=False, float_format='%.5f')
    pb_rows = [
        dict(benchmark=g, model=m, rho=v, lo=pb['cis'][(g, m)][0], hi=pb['cis'][(g, m)][1],
             hollow=((g, m) in pb['hollow']), overlap=((g, m) in pb['rings']))
        for (g, m), v in pb['table'].items()
    ]
    atomic_to_csv(pd.DataFrame(pb_rows), src_dir / '_mega_splits_fig3b_ood_heldout.csv', index=False, float_format='%.5f')
    p_c_out = p_c.copy()
    p_c_out['p_holm_s05'] = np.asarray(holm(p_c_out['p_two_s05']), dtype=float)
    p_c_out['p_holm'] = np.asarray(holm(p_c_out['p_two']), dtype=float)
    atomic_to_csv(p_c_out.reset_index(), src_dir / '_mega_splits_fig3c_pgym_sigma_heldout.csv', index=False, float_format='%.5f')
    pd_rows = [
        dict(
            model=k,
            thermo=pd_data['singles'][k]['x'],
            thermo_lo=pd_data['singles'][k]['x_lo'],
            thermo_hi=pd_data['singles'][k]['x_hi'],
            thermo_add=pd_data['singles'][k]['x_add'],
            nonstab=pd_data['singles'][k]['y'],
            nonstab_lo=pd_data['singles'][k]['y_lo'],
            nonstab_hi=pd_data['singles'][k]['y_hi'],
            nonstab_add=pd_data['singles'][k]['y_add'],
            n_seeds=pd_data['singles'][k]['n_seeds'],
            seeds=','.join(str(s) for s in pd_data['singles'][k]['seeds']),
            n_pg=pd_data['singles'][k]['n_pg'],
            n_pg_multi=pd_data['singles'][k]['n_pg_multi'],
            is_pareto=pd_data['singles'][k]['is_pareto'],
        )
        for k in pd_data['all_keys']
    ]
    atomic_to_csv(pd.DataFrame(pd_rows), src_dir / '_mega_splits_fig3d_pareto_single_models.csv', index=False, float_format='%.5f')

    # Render Figure 3 (matching Main Figure 3's 3-row portrait layout with spacious Panel d: 16.8 x 20.6 in)
    fig3 = plt.figure(figsize=(16.8, 20.6), facecolor='white')
    axa = fig3.add_axes([0.068, 0.778, 0.918, 0.200])
    axb = fig3.add_axes([0.068, 0.478, 0.458, 0.214])
    axc = fig3.add_axes([0.600, 0.478, 0.386, 0.214])
    axd = fig3.add_axes([0.080, 0.048, 0.906, 0.342])

    # --- Panel a (exact 8 Main Fig. 3a sets, all 11 Main Fig. 3a models with overlap rings & 8-set Holm p_IUT) ---
    hs3 = p05._draw_thermo(axa, th, ylim=(th['ymin'], 1.27))
    axa.set_yticks([t for t in np.arange(np.ceil(th['ymin'] * 5) / 5, 1.0001, 0.2)])
    axa.set_xticklabels([
        f"{LABEL.get(d, d)}\n({ext8_counts[d][0]:,}/{ext8_counts[d][1]:,})"
        for d in th['sets']
    ], fontsize=12.4, linespacing=0.95)
    axa.legend(
        handles=hs3, loc='upper center', bbox_to_anchor=(0.5, 0.994), ncol=6, fontsize=11.6,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.72, handletextpad=0.25, borderpad=0.28, labelspacing=0.22,
    )
    raw_vec_a = np.array([float(th['iut'].get(ds, np.nan)) for ds in th['sets']], dtype=float)
    holm_vec_a = holm(raw_vec_a)
    for i_ds, ds in enumerate(th['sets']):
        p_h = float(holm_vec_a[i_ds])
        if np.isfinite(p_h) and p_h < 0.05:
            y_pos = 0.955 if ds in ('ptmul', 'm1261') else (th['ymin'] + 0.032)
            va_pos = 'top' if ds in ('ptmul', 'm1261') else 'bottom'
            axa.text(
                i_ds, y_pos, rf'$p_{{\mathrm{{IUT,Holm}}}}{_fmt_piut(p_h)}$',
                ha='center', va=va_pos, fontsize=11.8, fontweight='semibold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#cccccc', alpha=0.90),
                zorder=9,
            )

    # --- Panel b ---
    b_label_ov = {'ESM-MSR': 'ESM-MSR σ = 1.0', 'ESM-MSR σ=0.5': 'ESM-MSR σ = 0.5'}
    style.dot_panel(
        axb, pb['groups'], pb['models'], pb['table'], pb['cis'],
        highlight=['ESM-MSR', 'ESM-MSR σ=0.5'], highlight_scale=1.05, hollow=pb['hollow'],
        ylabel="Spearman's ρ\n(mean over WTs / assays / domains)",
        xlabels=pb['labels'], rot=0, size=5.2, spread=0.84, ylim=(0.04, 1.32),
    )
    axb.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    offs_b = np.linspace(-0.42, 0.42, len(pb['models']))
    ov_short = p05._overlap_short_labels()
    # Canonical MegaScale test (tsuboyama_mega_test, SI Table S5 / _canonical_megascale_leak_audit.csv):
    # GeoDDG-3D P 13% (13.04%), ESM3ΔG P 3%, H 32% (2.82%, 31.65%).
    ov_short[('MegaScale', 'GeoDDG-3D')] = 'P 13%'
    ov_short[('MegaScale', 'ESM3ΔG')] = 'P 3%,\nH 32%'
    for (g, m) in sorted(pb['rings'], key=lambda k: pb['models'].index(k[1])):
        x_pt = pb['groups'].index(g) + offs_b[pb['models'].index(m)]
        y_pt = pb['table'][(g, m)]
        axb.plot(x_pt, y_pt, marker='o', ms=11.5, mfc='none', mec=style.RING, mew=1.1, ls='none', zorder=6)
        lbl = ov_short.get((g, m), 'train src' if g in ('x0', 'x1') else 'H')
        lo_ci, hi_ci = pb['cis'].get((g, m), (y_pt, y_pt))
        if (g, m) == ('MegaScale', 'GeoDDG-3D'):
            axb.annotate(
                lbl, (x_pt, y_pt), xytext=(x_pt - 0.14, lo_ci - 0.075), textcoords='data',
                ha='center', va='top', fontsize=10.2, fontweight='semibold', color=style.RING,
                linespacing=0.95,
                arrowprops=dict(arrowstyle='-', color=style.RING, lw=0.95, alpha=0.82, shrinkA=2.0, shrinkB=7.2),
                bbox=dict(fc='white', ec='none', alpha=0.80, pad=0.32), zorder=8,
            )
        elif (g, m) == ('MegaScale', 'ESM3ΔG'):
            axb.annotate(
                lbl, (x_pt, y_pt), xytext=(x_pt - 0.04, hi_ci + 0.065), textcoords='data',
                ha='center', va='bottom', fontsize=10.2, fontweight='semibold', color=style.RING,
                linespacing=0.95,
                arrowprops=dict(arrowstyle='-', color=style.RING, lw=0.95, alpha=0.82, shrinkA=2.0, shrinkB=7.2),
                bbox=dict(fc='white', ec='none', alpha=0.80, pad=0.32), zorder=8,
            )
        else:
            p05._annotate_panel_b_ring_label(axb, g, m, x_pt, y_pt, lo_ci, hi_ci, lbl, fontsize=10.2)

    for i_g, gk in enumerate(pb['groups']):
        p_v = float(pb['iut'].get(gk, np.nan))
        if np.isfinite(p_v) and p_v < 0.05:
            y_pos_b = 0.55 if gk == 'x1' else 0.068
            axb.text(
                i_g, y_pos_b, rf'$p_{{\mathrm{{IUT}}}}{_fmt_piut(p_v)}$',
                ha='center', va='bottom', fontsize=11.4, fontweight='semibold', color='#111111',
                bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#cccccc', alpha=0.90),
                zorder=9,
            )

    hs_b = [Line2D([0], [0], label=b_label_ov.get(m, MODELS[m]['label']), **style.marker_kwargs(m, size=6.8)) for m in pb['models']]
    hs_b.append(Line2D([0], [0], marker='o', ms=8.5, mfc='none', mec=style.RING, mew=1.1, ls='none', label='training overlap (GeoDDG-3D, ESM3ΔG)'))
    grey_v = '#555555'
    hs_b += [
        Line2D([0], [0], marker='s', ms=6.8, mfc=grey_v, mec=grey_v, ls='none', label='filled: singles + multi models'),
        Line2D([0], [0], marker='s', ms=6.8 * style.HOLLOW_SIZE, mfc='white', mec=grey_v, mew=style.HOLLOW_MEW, ls='none', label='hollow: singles / additive only'),
    ]
    axb.legend(
        handles=hs_b, loc='upper center', bbox_to_anchor=(0.50, 0.996), ncol=3, fontsize=9.2,
        frameon=True, facecolor='white', edgecolor='#cccccc', columnspacing=0.55, handletextpad=0.22, borderpad=0.26, labelspacing=0.20,
    )

    # --- Panel c ---
    _draw_panel_c_mega(axc, t_c, p_c)

    # --- Panel d ---
    _draw_panel_d_mega(axd, pd_data)

    # Polish typography (match Main Figure 3 overlap label legibility)
    axa.yaxis.label.set_fontsize(15.2)
    axa.tick_params(axis='y', labelsize=13.4)
    for t in axa.texts:
        if 'IUT' not in t.get_text():
            t.set_fontsize(10.8)
    axb.yaxis.label.set_fontsize(14.8)
    axb.tick_params(axis='y', labelsize=13.4)
    axb.tick_params(axis='x', labelsize=12.0)
    axc.tick_params(axis='y', labelsize=13.4)
    axd.tick_params(axis='both', labelsize=13.4)

    fig3.canvas.draw()
    for ax_x, lt, dx, dy in (
        (axa, 'a', -0.058, 0.022),
        (axb, 'b', -0.058, 0.048),
        (axc, 'c', -0.058, 0.048),
        (axd, 'd', -0.072, 0.026),
    ):
        pos = ax_x.get_position()
        fig3.text(pos.x0 + dx, pos.y1 + dy, lt, ha='left', va='top', fontsize=19.2, fontweight='bold')

    out_path = supp_dir / '_mega_splits_fig3'
    style.save(fig3, out_path)

    ext8_str = ', '.join(f'{LABEL.get(d, d)} ({ext8_counts[d][0]:,}/{ext8_counts[d][1]:,})' for d in th['sets'])
    cc = pd_data['cat_counts']
    n_s05_wt = int(t_c.loc[~t_c['homologous'], 'rho_s05'].notna().sum())
    s_d = pd_data['singles']
    n_m_pg = s_d[ESM3_M_NAME]['n_pg'] if ESM3_M_NAME in s_d else 0
    n_l_pg = s_d[ESM3_L_NAME]['n_pg'] if ESM3_L_NAME in s_d else 0
    pf_names = ', '.join(pd_data['pf_keys'])
    def _esmc_cov_str(k: str) -> str:
        info = s_d.get(k, {})
        ns_k = len(info.get('seeds', []))
        n_pg_k = info.get('n_pg', 0)
        n_ns_m = info.get('n_ns_multi', 12)
        by_s = info.get('n_pg_multi_by_seed')
        if by_s is not None:
            m_str = '/'.join(str(x) for x in by_s) + f' of {n_ns_m} multi-mutant PGym per seed'
        else:
            m_str = f"{info.get('n_pg_multi', 0)}/{n_ns_m} multi-mutant PGym"
        return f'{ns_k}/3 seeds, 12/12 EXT12, {n_pg_k}/{pd_data["n_ns_dms"]} PGym WT, {m_str}'

    def _esmc_zs_str(k: str) -> str:
        info = s_d.get(k, {})
        n_m = info.get('n_pg_multi', 0)
        n_t = info.get('n_ns_multi', 12)
        if n_m > 0:
            return f"12/12 EXT12 sets, {info.get('n_pg', 0)}/{pd_data['n_ns_dms']} PGym WT, and {n_m}/{n_t} multi-mutant PGym"
        return f"WT-only (12/12 EXT12, {info.get('n_pg', 0)}/{pd_data['n_ns_dms']} PGym WT)"

    any_esmc_fb = any(
        any(x < s_d.get(k, {}).get('n_ns_multi', 12) for x in (s_d.get(k, {}).get('n_pg_multi_by_seed') or [s_d.get(k, {}).get('n_pg_multi', 0)]))
        for k in ('ESMC-600M-MSR', 'ESMC-600M-MSR σ=0.5', 'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5')
    )
    fb_clause = '; WT-view fallback wherever dual-view multi-mutant PGym predictions are absent' if any_esmc_fb else ''
    esmc_cov_note = (
        f"zero-shot ESMC-600M covers {_esmc_zs_str('ESMC-600M')}; "
        f"zero-shot ESMC-6B covers {_esmc_zs_str('ESMC-6B')}. "
        f"Canonical ESMC-600M-MSR (σ = 1.0: {_esmc_cov_str('ESMC-600M-MSR')}; σ = 0.5: {_esmc_cov_str('ESMC-600M-MSR σ=0.5')}) "
        f"and Canonical ESMC-6B-MSR (σ = 1.0: {_esmc_cov_str('ESMC-6B-MSR')}; σ = 0.5: {_esmc_cov_str('ESMC-6B-MSR σ=0.5')}"
        f"{fb_clause}; EXT12 Dual-view 3/3 seeds complete)."
    )
    ann_dir = supp_dir / 'annotations'
    ann_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        ann_dir / '_mega_splits_fig3.txt',
        f"""Supplementary Figure — Canonical MegaScale Split (mega_splits) Recreation of Main Figure 3 (External Benchmarks Held Out Against mega_splits Train + Val)
=========================================================================================================================================================

Reproduction of Main Figure 3 (panels a–d) using transfer models trained on the canonical MegaScale split (`mega_splits`, 3 seeds each averaged; B = {B:,} bootstrap). Every external benchmark is strictly filtered using the canonical four-part sequence + structure homology rule (MMseqs2 E <= 1e-3, BLOSUM62 shorter-chain local identity > 0.40, Foldseek E <= 1e-3, or Foldseek TM-score > 0.70) against all 270 canonical `mega_splits` train + validation domains (239 train + 31 val).

a. External thermostability (pooled Spearman's rho, 95% mutation-level x seed bootstrap CIs) across the exact 8 Main Figure 3a benchmarks (Ssym, S461, K2369, S783, S2648, Q3421, S8754, and PTMUL) after removing proteins homologous to `mega_splits` train+val: {ext8_str}. Shows all 11 Main Figure 3a models (including GeoDDG-3D and ESM3ΔG marked with red open rings and full-benchmark overlap tier annotations matching Main Figure 3a; Supplementary Tables S5–S6 (tab:si_leakage_audit_main, tab:si_leakage_audit_supp)). Hollow markers indicate singles-trained / additive versions (including canonical ProSST WT-view and additive ThermoMPNN on PTMUL); filled markers indicate multi-mutant versions. Compact boxes show one-sided Berger (1982) intersection-union p_IUT adjusted by step-down Holm-Bonferroni across the 8 displayed datasets (p_IUT,Holm < 0.05) where ESM-MSR (σ = 1.0) simultaneously beats all clean non-MSR comparators.
b. Held-out benchmarks (per-domain / per-WT / per-assay mean Spearman's rho, 95% unit x seed bootstrap CIs) matching Main Figure 3b's 5-column layout: canonical MegaScale test ({pb['n_ms']} test domains), MGnify ({pb['n_mg']:,} of 6,066 scorable WTs retained), Rocklin de novo ({pb['n_rk']:,} scorable WTs retained), ProteinGym ({pb['n_pg']} of 217 assays retained: Stability 6/66, Expression 18/18, Activity 35/43, Binding 9/13, OrganismalFitness 63/77), and Domainome ({pb['n_dom']} of 522 domains retained). All canonical transfer models use deployed single/multi-mutant readouts across every benchmark (ESM-MSR WT-view on singles + Dual-view on multi; Mutate Everything Stage 1 on singles + Stage 2 on multi across 91/91 MGnify shards and Rocklin; ThermoMPNN on singles + ThermoMPNN-D on multi; trained-adapter SPURS single on singles + SPURS-multi on multi); ProSST uses canonical WT-view across all five benchmarks. Red open rings mark documented training overlap for GeoDDG-3D and ESM3ΔG matching SI Table S5 (>= 0.5% M/m/P/H rule).
c. ProteinGym per-category delta-rho versus canonical independent-masked ESM3-small-open for canonical ESM-MSR across sigma = 0, 0.5, and 1.0 (WT-view). Colored points/boxes show the {pb['n_pg']} held-out assays; grey x marks show the {217 - pb['n_pg']} assays homologous to `mega_splits` train+val (excluded from boxes, medians, UniProt-grouped means, and per-sigma Holm-Bonferroni adjusted [m = 5 categories per sigma] two-sided bootstrap p-value stars).
d. Single-model Pareto frontier matching Main Figure 3d (no 2-way ensembles): pooled & deduplicated held-out external thermostability across the exact 12 Main Figure 3d ΔΔG sets (Ssym, S461, S669, K2369, K3822, S783, S2648, Q3421, S8754, PTMUL, PTMUL-D, and M1261; excl. S571, n = {pd_data['n_ext_muts']:,} unique variants across {pd_data['n_ext_cl']} protein clusters) versus Non-Stability ProteinGym ({pd_data['n_ns_dms']} held-out assays: Expression [{cc['Expression']}], Activity [{cc['Activity']}], Binding [{cc['Binding']}], Organismal fitness [{cc['OrganismalFitness']}]) across all 9 clean canonical models (including ProSST Dual-view companion), larger zero-shot ESM3-medium ({n_m_pg}/{pd_data['n_ns_dms']}) and ESM3-large ({n_l_pg}/{pd_data['n_ns_dms']}), sequence-only zero-shot ESMC-600M and ESMC-6B, and canonical fine-tuned ESMC-600M-MSR and ESMC-6B-MSR at σ = 0.5 and 1.0. Filled markers show multi-mutant-capable readouts; hollow markers show pure additive (WT/singles) counterparts connected by a thin line when separated. Dashed red staircase marks the single-model Pareto frontier ({len(pd_data['pf_keys'])}/{len(pd_data['pf_pool'])}: {pf_names}); faint capless crosshairs show 95% joint bootstrap CIs. Top-right callout gives one-sided Berger p_IUT comparing canonical ESM-MSR against the three other MegaScale transfer models (Mutate Everything, ThermoMPNN, SPURS): Thermostability p_IUT = {pd_data['piut']['thermo']:.4f}, Function p_IUT = {pd_data['piut']['func']:.4f}.

Completeness Notes (Canonical MegaScale Split):
  1. Canonical-split ESM-MSR (sigma = 1.0 and 0.5, Dual-view on multi-mutants), Mutate Everything, ThermoMPNN(-D), and SPURS(-multi, trained adapter) are complete across all 12 Main Figure 3d external thermostability benchmarks (including PTMUL, PTMUL-D, and M1261), MegaScale test, MGnify, Rocklin de novo, Domainome, and ProteinGym.
  2. Mutate Everything uses Stage 1 (singles) + Stage 2 (multi) on all external thermostability benchmarks, MegaScale test, MGnify (all 91/91 shards, 3 seeds), Rocklin de novo, and ProteinGym (lacking the same 2 >2,000-aa assays BRCA2 and POLG as HR).
  3. On ProteinGym, canonical ESM-MSR sigma = 0.5 covers {n_s05_wt}/{pb['n_pg']} held-out WT assays and 16/16 held-out multi-mutant assays. Panel c shows sigma in {{0, 0.5, 1.0}} (intermediate ticks 0.25 and 0.75 were not evaluated on the canonical split).
  4. Panel d ESMC / ESMC-MSR coverage: {esmc_cov_note}
""",
    )
    print(f'[mega_fig3] Saved {out_path}.{{png,pdf}}')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--from-cache', action='store_true', help='Reuse cached B-replicate bundle for instant layout tweaks')
    ap.add_argument('--reuse-bc', action='store_true', help='Reuse cached Panels b & c while recomputing Panels a & d')
    ap.add_argument('--reuse-bcd', action='store_true', help='Reuse cached Panels b, c, & d while recomputing Panel a only')
    args = ap.parse_args()
    build_mega_splits_fig3(B=args.B, from_cache=args.from_cache, reuse_bc=args.reuse_bc, reuse_bcd=args.reuse_bcd)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
