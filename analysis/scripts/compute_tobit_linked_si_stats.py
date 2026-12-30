#!/usr/bin/env python3
"""Compute Tobit-linked ESM-MSR (and ESM-MSR sigma=0.5) metrics, paired bootstrap p-values,
and unlinked latent RMSEs across ALL cDNA-proteolysis benchmarks where dG_wt is available:
  - MegaScale capped test: S2a (Overall/Stab/Destab), S2b (Doubles Epi/Add),
    S2d (Backbone/Origin), S3a (5-level Epistasis Hierarchy), S3b (Epistasis RMSE & MCC),
    S4c (MegaScale raw pooled RMSE), S6b (MegaScale Singles Pool r & RMSE).
  - Canonical MegaScale split (mega_splits): S2c (Overall/Stab/Destab & Doubles Epi/Add).
  - Held-out MGnify & Rocklin (S5a): unlinked latent RMSEs (primary ESM-MSR is already Tobit-linked).

Saves to analysis/results/00_supplementary_figs/tables/_tobit_linked_si_overrides.csv.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

WT_SI = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('MSR_ROOT', WT_SI)).expanduser()
OUT_CSV = WT_SI / 'analysis/results/00_supplementary_figs/tables/_tobit_linked_si_overrides.csv'

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis.data import _align_id, load_frame  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.paths import atomic_to_csv, resolve_family_dir  # noqa: E402
from msr_analysis.stats import model_family_for_seed_pairing, seed_weights_for_family  # noqa: E402
from msr_analysis.tobit import TOBIT  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ALL_ESM3_SI_MODELS,
    ALL_ESM_FAMILY_SI_MODELS,
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    ESMC6B_MSR_NAME,
    ESMC6B_MSR_S05_NAME,
    ESMC6B_ZS_NAME,
    ESMC_MSR_NAME,
    ESMC_MSR_S05_NAME,
    ESMC_ZS_NAME,
    MSR_DUAL_ALWAYS_NAME,
    MSR_INDEP_NAME,
    MSR_S0_NAME,
    MSR_WT_ONLY_NAME,
    TOBIT_LINKED_SI_MODELS,
    ZERO_SHOT_ESM3_MODELS,
    ZERO_SHOT_ESM_FAMILY_MODELS,
    load_canonical_esmc_on_frame,
    load_mgnify_rocklin_pred,
    load_mgnify_rocklin_pred_2d,
    load_model_on_frame,
    load_unistab_mgnify_rocklin,
    per_group_pearson_vec,
    per_group_rmse_vec,
    seed_sd,
)

H_LINK = tobit_link(**TOBIT)
# NOTE: Pre-publication default is B = 1,000; before final manuscript publication,
# absolutely every bootstrapped table MUST be re-run with --B 10000.
B_BOOT = 1000
B_EPI_HIER = 1000

# Arms trained directly on observed ddG (no Tobit observation model) must NEVER be Tobit-linked.
UNLINKED_ABLATION_ARMS = {'FINAL_p0_naive_norank', 'FINAL_p0_mse', 'FINAL_p0_naive', 'FINAL_p0_unlinked'}

# Arm-specific Tobit floor parameters (mu_f, sigma_f) for floor-ablation arms.
ARM_TOBIT_FLOORS: dict[str, tuple[float, float]] = {
    'FINAL_p0_deepfloor': (-1.0, 1.0),
    'FINAL_p0_floor0': (0.0, 0.5),
    'FINAL_p0_tobit05': (0.5, 1.0),
}


def tobit_params_for_arm(fam: str = 'FINAL_p0') -> dict[str, float] | None:
    """Return Tobit floor parameters for ``fam``, or ``None`` if ``fam`` must remain unlinked."""
    if fam in UNLINKED_ABLATION_ARMS:
        return None
    if fam in ARM_TOBIT_FLOORS:
        mu_f, sigma_f = ARM_TOBIT_FLOORS[fam]
        return dict(TOBIT, mu_f=mu_f, sigma_f=sigma_f)
    return dict(TOBIT)


def load_ctx_preds(fr, folder: str, fam: str = 'FINAL_p0', col: str = 'combined_pred') -> np.ndarray | None:
    """Load 3-seed context-control predictions from final_ctx aligned to fr.spine."""
    sp = fr.spine
    ids_ref = sp['id'].astype(str).to_numpy()
    arrs = []
    for s in (1, 2, 3):
        f = next(
            (
                cand
                for base in (ROOT / 'final_ctx' / 'predictions' / folder, ROOT / 'final_ctx' / folder)
                for ckpt_sub in ('checkpoints', 'final_checkpoints')
                for cand in (resolve_family_dir(base / ckpt_sub, fam) / f's{s}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv',)
                if cand.exists()
            ),
            None,
        )
        if f is None:
            return None
        hdr = set(pd.read_csv(f, nrows=0).columns)
        if col not in hdr:
            return None
        if 'id' in hdr:
            df_c = pd.read_csv(f, usecols=['id', col], low_memory=False)
            a = _align_id(ids_ref, df_c['id'].astype(str).to_numpy(), df_c[col].to_numpy(float))
        elif 'code' in hdr and 'mut_type' in hdr:
            df_c = pd.read_csv(f, usecols=['code', 'mut_type', col], low_memory=False)
            df_c['code'] = df_c['code'].astype(str)
            df_c['mut_type'] = df_c['mut_type'].astype(str)
            df_c = df_c.drop_duplicates(['code', 'mut_type'])
            a = pd.DataFrame({'code': sp['code'].astype(str), 'mut_type': sp['mut'].astype(str)}).merge(
                df_c, on=['code', 'mut_type'], how='left'
            )[col].to_numpy(float)
        else:
            return None
        if not np.isfinite(a).any():
            return None
        arrs.append(a)
    return np.vstack(arrs) if len(arrs) == 3 else None


def apply_link(P: np.ndarray, dg_wt: np.ndarray, fam: str = 'FINAL_p0') -> np.ndarray:
    P2 = np.atleast_2d(np.asarray(P, dtype=float))
    t_params = tobit_params_for_arm(fam)
    if t_params is None:
        return P2.copy()
    h = H_LINK if t_params == TOBIT else tobit_link(**t_params)
    return h(dg_wt[None, :] + P2) - dg_wt[None, :]


def deployed_arr(fr, single_key: str, multi_key: str) -> np.ndarray:
    n1 = (fr.spine['n_mut'].to_numpy(int) == 1)
    ps = np.atleast_2d(np.asarray(fr.preds[single_key], dtype=float))
    pm = np.atleast_2d(np.asarray(fr.preds[multi_key], dtype=float))
    n_s = min(ps.shape[0], pm.shape[0])
    return np.where(n1[None, :], ps[:n_s], pm[:n_s])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(pearsonr(x[ok], y[ok]).statistic)


def safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


def safe_mcc(pred_pos: np.ndarray, true_pos: np.ndarray) -> float:
    tp = float(np.sum(pred_pos & true_pos))
    tn = float(np.sum((~pred_pos) & (~true_pos)))
    fp = float(np.sum(pred_pos & (~true_pos)))
    fn = float(np.sum((~pred_pos) & true_pos))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def one_sided_p(diffs: np.ndarray) -> float:
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return np.nan
    return float((np.sum(diffs <= 0.0) + 1.0) / (len(diffs) + 1.0))


def delta_ci95(diffs: np.ndarray) -> tuple[float, float]:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return (np.nan, np.nan)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (float(lo), float(hi))


def _row(
    section, benchmark, subset, model,
    val=np.nan, r=np.nan, rmse=np.nan, p=np.nan,
    B=B_BOOT, is_unlinked=False,
    val_sd=np.nan, r_sd=np.nan, rmse_sd=np.nan, n_seeds=1, wt_fallback=False,
    ci95_lo=np.nan, ci95_hi=np.nan,
):
    return {
        'section': section,
        'benchmark': benchmark,
        'subset': subset,
        'model': model,
        'value': val,
        'value_sd': val_sd,
        'pearson_r': r,
        'pearson_r_sd': r_sd,
        'rmse': rmse,
        'rmse_sd': rmse_sd,
        'p_one_sided': p,
        'ci95_lo': float(ci95_lo) if np.isfinite(ci95_lo) else np.nan,
        'ci95_hi': float(ci95_hi) if np.isfinite(ci95_hi) else np.nan,
        'n_seeds': int(n_seeds),
        'B': int(B),
        'is_unlinked': bool(is_unlinked),
        'wt_fallback': bool(wt_fallback),
    }


def eval_per_group_panel(
    fr,
    msr_linked: np.ndarray,
    msr_unlinked: np.ndarray,
    comparators: list[tuple[str, np.ndarray]],
    mask: np.ndarray,
    group_col: str,
    section: str,
    benchmark: str,
    subset: str,
    seed: int = 42,
) -> list[dict]:
    sp = fr.spine
    y = sp['y'].to_numpy(float)
    groups = sp[group_col].astype(str).to_numpy()
    uniq_g = sorted(np.unique(groups[mask]))

    def per_grp_stats(P: np.ndarray):
        P2 = np.atleast_2d(np.asarray(P, dtype=float))
        n_s = P2.shape[0]
        rhos, rs, rms = {}, {}, {}
        for g in uniq_g:
            m = mask & (groups == g)
            if m.sum() < 3:
                continue
            r_s = [safe_spearman(P2[s, m], y[m]) for s in range(n_s)]
            p_s = [safe_pearson(P2[s, m], y[m]) for s in range(n_s)]
            e_s = [safe_rmse(P2[s, m], y[m]) for s in range(n_s)]
            if all(np.isfinite(r_s)):
                rhos[g] = np.array(r_s, dtype=float)
                rs[g] = np.array(p_s, dtype=float)
                rms[g] = np.array(e_s, dtype=float)
        return rhos, rs, rms, n_s

    def _agg_mat(mat_dict: dict[str, np.ndarray], keys: list[str]) -> tuple[float, float]:
        M = np.vstack([mat_dict[g] for g in keys])  # (n_g, n_s)
        per_s = np.nanmean(M, axis=0)
        return float(np.nanmean(per_s)), seed_sd(per_s)

    m_rho, m_r, m_rm, ns_m = per_grp_stats(msr_linked)
    u_rho, u_r, u_rm, ns_u = per_grp_stats(msr_unlinked)
    valid_g = sorted(m_rho.keys())
    n_g = len(valid_g)

    rng = np.random.default_rng(seed)
    g_w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B_BOOT).astype(float) / n_g
    sw_cache: dict[tuple[str, int], np.ndarray] = {}

    def _sw(mname: str, ns: int) -> np.ndarray | None:
        if ns <= 1:
            return None
        fam = model_family_for_seed_pairing(mname)
        key = (fam, ns)
        if key not in sw_cache:
            sw_cache[key] = seed_weights_for_family(fam, ns, B_BOOT, base_seed=seed * 31 + 7)
        return sw_cache[key]

    def _boot_reps(gw_sub: np.ndarray, M: np.ndarray, mname: str) -> np.ndarray:
        ns = M.shape[1]
        sw = _sw(mname, ns)
        if sw is not None:
            return np.einsum('bg,gs,bs->b', gw_sub, M, sw)
        return gw_sub @ M.mean(axis=1)

    g_idx = {g: i for i, g in enumerate(valid_g)}

    pt_rho_m, sd_rho_m = _agg_mat(m_rho, valid_g)
    pt_r_m, sd_r_m = _agg_mat(m_r, valid_g)
    pt_rm_m, sd_rm_m = _agg_mat(m_rm, valid_g)

    common_u = [g for g in valid_g if g in u_rho]
    if common_u:
        idx_u = [g_idx[g] for g in common_u]
        gw_u = g_w[:, idx_u]
        gw_u = gw_u / np.maximum(gw_u.sum(axis=1, keepdims=True), 1e-12)
        Mm_u = np.vstack([m_rho[g] for g in common_u])
        Mu = np.vstack([u_rho[g] for g in common_u])
        reps_mu = _boot_reps(gw_u, Mm_u, 'ESM-MSR')
        reps_u = _boot_reps(gw_u, Mu, 'ESM-MSR (unlinked)')
        pt_rho_u, sd_rho_u = _agg_mat(u_rho, common_u)
        pt_r_u, sd_r_u = _agg_mat(u_r, common_u)
        pt_rm_u, sd_rm_u = _agg_mat(u_rm, common_u)
        d_u = reps_mu - reps_u
        same_u = (Mm_u.shape == Mu.shape and np.allclose(Mm_u, Mu, atol=1e-12, rtol=0.0))
        p_u = np.nan if same_u else one_sided_p(d_u)
        ci_lo_u, ci_hi_u = (np.nan, np.nan) if same_u else delta_ci95(d_u)
    else:
        pt_rho_u = sd_rho_u = pt_r_u = sd_r_u = pt_rm_u = sd_rm_u = p_u = np.nan
        ci_lo_u = ci_hi_u = np.nan

    out = [
        _row(section, benchmark, subset, 'ESM-MSR', val=pt_rho_m, val_sd=sd_rho_m,
             r=pt_r_m, r_sd=sd_r_m, rmse=pt_rm_m, rmse_sd=sd_rm_m, p=np.nan, n_seeds=ns_m),
        _row(section, benchmark, subset, 'ESM-MSR (unlinked)', val=pt_rho_u, val_sd=sd_rho_u,
             r=pt_r_u, r_sd=sd_r_u, rmse=pt_rm_u, rmse_sd=sd_rm_u, p=p_u,
             ci95_lo=ci_lo_u, ci95_hi=ci_hi_u, n_seeds=ns_u, is_unlinked=True),
    ]

    for cname, carr in comparators:
        c_rho, c_r, c_rm, ns_c = per_grp_stats(carr)
        common = [g for g in valid_g if g in c_rho]
        if not common:
            continue
        idx_c = [g_idx[g] for g in common]
        gw_c = g_w[:, idx_c]
        gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
        Mm = np.vstack([m_rho[g] for g in common])
        Mc = np.vstack([c_rho[g] for g in common])
        reps_m = _boot_reps(gw_c, Mm, 'ESM-MSR')
        reps_c = _boot_reps(gw_c, Mc, cname)
        same_mc = (Mm.shape == Mc.shape and np.allclose(Mm, Mc, atol=1e-12, rtol=0.0))
        d_mc = reps_m - reps_c
        p_cmp = np.nan if same_mc else one_sided_p(d_mc)
        ci_lo_c, ci_hi_c = (np.nan, np.nan) if same_mc else delta_ci95(d_mc)
        pt_rho_c, sd_rho_c = _agg_mat(c_rho, common)
        pt_r_c, sd_r_c = _agg_mat(c_r, common)
        pt_rm_c, sd_rm_c = _agg_mat(c_rm, common)
        out.append(_row(
            section, benchmark, subset, cname,
            val=pt_rho_c, val_sd=sd_rho_c,
            r=pt_r_c, r_sd=sd_r_c,
            rmse=pt_rm_c, rmse_sd=sd_rm_c,
            p=p_cmp, ci95_lo=ci_lo_c, ci95_hi=ci_hi_c, n_seeds=ns_c,
        ))
    return out


def compute_s2_megascale() -> list[dict]:
    print('[1/5] Computing Tobit-linked S2a, S2b, S2c, S2d...')
    rows: list[dict] = []

    # ---- Homology-Restricted MegaScale capped test (S2a, S2b, S2d) ----
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    use = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)
    dg = sp['dG_wt'].to_numpy(float)
    n_mut = sp['n_mut'].to_numpy(int)

    msr_dep_un = deployed_arr(fr, 'msrp0:wt', 'msrp0:comb')
    msr_dep_lk = apply_link(msr_dep_un, dg)
    msr_cb_all_lk = apply_link(fr.preds['msrp0:comb'], dg)
    msr_wt_all_lk = apply_link(fr.preds['msrp0:wt'], dg)
    msr05_dep_lk = apply_link(deployed_arr(fr, 'msrp0@0.5:wt', 'msrp0@0.5:comb'), dg)
    esm3_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM_FAMILY_SI_MODELS}

    comps_dep = [
        ('ESM-MSR Dual-View (incl. singles)', msr_cb_all_lk),
        ('ESM-MSR (WT-view only)', msr_wt_all_lk),
        (MSR_INDEP_NAME, apply_link(esm3_cap[MSR_INDEP_NAME]['dep'], dg)),
        ('ESM-MSR σ=0.5', msr05_dep_lk),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['dep'], dg)),
        (ESMC_MSR_NAME, apply_link(esm3_cap[ESMC_MSR_NAME]['dep'], dg)),
        (ESMC_MSR_S05_NAME, apply_link(esm3_cap[ESMC_MSR_S05_NAME]['dep'], dg)),
        (ESMC6B_MSR_NAME, apply_link(esm3_cap[ESMC6B_MSR_NAME]['dep'], dg)),
        (ESMC6B_MSR_S05_NAME, apply_link(esm3_cap[ESMC6B_MSR_S05_NAME]['dep'], dg)),
        ('SPURS', deployed_arr(fr, 'spurs', 'spursm')),
        ('MutateEverything', deployed_arr(fr, 'me1', 'me2')),
        ('ThermoMPNN', deployed_arr(fr, 'tmpnn', 'tmpnnd')),
        ('UniStab', fr.preds['unistab']),
        ('GeoDDG-3D', fr.preds['geoddg']),
        ('Rosetta', fr.preds['rosetta']),
        ('DDGemb', fr.preds['ddgemb']),
        ('ESMtherm', fr.preds['esmtherm']),
        ('IFUM (WT backbone)', fr.preds['ifum_wt']),
        ('IFUM (ESMFold)', fr.preds['ifum_esmfold']),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['dep']),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['dep']),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['dep']),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['dep']),
        (ESMC_ZS_NAME, esm3_cap[ESMC_ZS_NAME]['dep']),
        (ESMC6B_ZS_NAME, esm3_cap[ESMC6B_ZS_NAME]['dep']),
        ('ProteinMPNN', fr.preds['pmpnn']),
        ('ProSST', fr.preds['prosst']),
    ]

    for sub, m_sub in [
        ('per_domain_mean_spearman_overall', use),
        ('per_domain_mean_spearman_singles', use & (n_mut == 1)),
        ('per_domain_mean_spearman_stabilizing', use & (y > 0)),
        ('per_domain_mean_spearman_destabilizing', use & (y <= 0)),
    ]:
        rows.extend(eval_per_group_panel(
            fr, msr_dep_lk, msr_dep_un, comps_dep, m_sub, 'group',
            section='megascale_s2a', benchmark='MegaScale_capped_test', subset=sub,
        ))

    # S2b: Doubles Epistatic & Additive
    dbl = use & (n_mut == 2)
    msr_cb_un = np.atleast_2d(fr.preds['msrp0:comb'])
    msr_cb_lk = apply_link(msr_cb_un, dg)
    msr_wt_un = np.atleast_2d(fr.preds['msrp0:wt+'])
    msr_wt_lk = apply_link(msr_wt_un, dg)

    comps_epi = [
        (MSR_INDEP_NAME, apply_link(esm3_cap[MSR_INDEP_NAME]['comb'], dg)),
        ('ESM-MSR σ=0.5', apply_link(fr.preds['msrp0@0.5:comb'], dg)),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['comb'], dg)),
        (ESMC_MSR_NAME, apply_link(esm3_cap[ESMC_MSR_NAME]['comb'], dg)),
        (ESMC_MSR_S05_NAME, apply_link(esm3_cap[ESMC_MSR_S05_NAME]['comb'], dg)),
        (ESMC6B_MSR_NAME, apply_link(esm3_cap[ESMC6B_MSR_NAME]['comb'], dg)),
        (ESMC6B_MSR_S05_NAME, apply_link(esm3_cap[ESMC6B_MSR_S05_NAME]['comb'], dg)),
        ('SPURS', fr.preds['spursm']),
        ('MutateEverything', fr.preds['me2']),
        ('ThermoMPNN', fr.preds['tmpnnd']),
        ('UniStab', fr.preds['unistab']),
        ('GeoDDG-3D', fr.preds['geoddg']),
        ('Rosetta', fr.preds['rosetta']),
        ('DDGemb', fr.preds['ddgemb']),
        ('ESMtherm', fr.preds['esmtherm']),
        ('IFUM (WT backbone)', fr.preds['ifum_wt']),
        ('IFUM (ESMFold)', fr.preds['ifum_esmfold']),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['comb']),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['comb']),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['comb']),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['comb']),
        (ESMC_ZS_NAME, esm3_cap[ESMC_ZS_NAME]['comb']),
        (ESMC6B_ZS_NAME, esm3_cap[ESMC6B_ZS_NAME]['comb']),
        ('ProteinMPNN', fr.preds['pmpnn']),
    ]
    ctx_capped = load_ctx_preds(fr, 'splits_oct06_capped-test', 'FINAL_p0')
    if ctx_capped is not None:
        comps_epi.insert(1, ('ESM-MSR ctx ctrl', apply_link(ctx_capped, dg)))
    comps_add = [
        (MSR_INDEP_NAME, apply_link(esm3_cap[MSR_INDEP_NAME]['wt+'], dg)),
        ('ESM-MSR σ=0.5', apply_link(fr.preds['msrp0@0.5:wt+'], dg)),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['wt+'], dg)),
        (ESMC_MSR_NAME, apply_link(esm3_cap[ESMC_MSR_NAME]['wt+'], dg)),
        (ESMC_MSR_S05_NAME, apply_link(esm3_cap[ESMC_MSR_S05_NAME]['wt+'], dg)),
        (ESMC6B_MSR_NAME, apply_link(esm3_cap[ESMC6B_MSR_NAME]['wt+'], dg)),
        (ESMC6B_MSR_S05_NAME, apply_link(esm3_cap[ESMC6B_MSR_S05_NAME]['wt+'], dg)),
        ('SPURS', fr.preds['spurs']),
        ('MutateEverything', fr.preds['me1']),
        ('ThermoMPNN', fr.preds['tmpnn']),
        ('UniStab', fr.preds['unistab+']),
        ('GeoDDG-3D', fr.preds['geoddg+']),
        ('Rosetta', fr.preds['rosetta+']),
        ('DDGemb', fr.preds['ddgemb+']),
        ('ESMtherm', fr.preds['esmtherm+']),
        ('IFUM (WT backbone)', fr.preds['ifum_wt+']),
        ('IFUM (ESMFold)', fr.preds['ifum_esmfold+']),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['wt+']),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['wt+']),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['wt+']),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['wt+']),
        (ESMC_ZS_NAME, esm3_cap[ESMC_ZS_NAME]['wt+']),
        (ESMC6B_ZS_NAME, esm3_cap[ESMC6B_ZS_NAME]['wt+']),
        ('ProteinMPNN', fr.preds['pmpnn+']),
    ]
    rows.extend(eval_per_group_panel(
        fr, msr_cb_lk, msr_cb_un, comps_epi, dbl, 'group',
        section='megascale_s2b', benchmark='MegaScale_capped_test_doubles', subset='per_domain_mean_spearman_epistatic',
    ))
    rows.extend(eval_per_group_panel(
        fr, msr_wt_lk, msr_wt_un, comps_add, dbl, 'group',
        section='megascale_s2b', benchmark='MegaScale_capped_test_doubles', subset='per_domain_mean_spearman_additive',
    ))

    # S2d: Backbone (code != group => 7 destabilized, 30 native) & Origin (20 natural, 13 synthetic)
    is_destab = (sp['code'].astype(str) != sp['group'].astype(str)).to_numpy()
    rows.extend(eval_per_group_panel(
        fr, msr_dep_lk, msr_dep_un, comps_dep, use & (~is_destab), 'code',
        section='megascale_s2d', benchmark='MegaScale_capped_test_backbone', subset='per_code_mean_spearman_native',
    ))
    rows.extend(eval_per_group_panel(
        fr, msr_dep_lk, msr_dep_un, comps_dep, use & is_destab, 'code',
        section='megascale_s2d', benchmark='MegaScale_capped_test_backbone', subset='per_code_mean_spearman_destabilized',
    ))
    is_synth = sp['group'].astype(str).str.contains(r'rd\d|TrROS|EEHEE|HEEH|HHH|EHEE|r\d+_', regex=True).to_numpy()
    rows.extend(eval_per_group_panel(
        fr, msr_dep_lk, msr_dep_un, comps_dep, use & (~is_synth), 'group',
        section='megascale_s2d', benchmark='MegaScale_capped_test_origin', subset='per_group_mean_spearman_natural',
    ))
    rows.extend(eval_per_group_panel(
        fr, msr_dep_lk, msr_dep_un, comps_dep, use & is_synth, 'group',
        section='megascale_s2d', benchmark='MegaScale_capped_test_origin', subset='per_group_mean_spearman_synthetic',
    ))

    # ---- Canonical MegaScale split (mega_splits) S2c ----
    fr_m = load_frame('tsuboyama_mega_test', include_overlapped_esm3dg=True)
    sp_m = fr_m.spine
    use_m = sp_m['use'].to_numpy(bool)
    y_m = sp_m['y'].to_numpy(float)
    dg_m = sp_m['dG_wt'].to_numpy(float)
    n_mut_m = sp_m['n_mut'].to_numpy(int)

    m_dep_un = deployed_arr(fr_m, 'msrp0:wt', 'msrp0:comb')
    m_dep_lk = apply_link(m_dep_un, dg_m)
    m_cb_all_lk = apply_link(fr_m.preds['msrp0:comb'], dg_m)
    m_wt_all_lk = apply_link(fr_m.preds['msrp0:wt'], dg_m)
    m_s05_dep_lk = apply_link(deployed_arr(fr_m, 'msrp0@0.5:wt', 'msrp0@0.5:comb'), dg_m)
    esm3_mega = {m: load_model_on_frame(fr_m, 'tsuboyama_mega_test', m) for m in ALL_ESM_FAMILY_SI_MODELS}
    esmc_canon_names = (ESMC_MSR_NAME, ESMC_MSR_S05_NAME, ESMC6B_MSR_NAME, ESMC6B_MSR_S05_NAME)
    esmc_canon = {m: load_canonical_esmc_on_frame(fr_m, 'tsuboyama_mega_test', m) for m in esmc_canon_names}

    comps_m_dep = [
        ('ESM-MSR Dual-View (incl. singles)', m_cb_all_lk),
        ('ESM-MSR (WT-view only)', m_wt_all_lk),
        ('ESM-MSR σ=0.5', m_s05_dep_lk),
        (MSR_S0_NAME, apply_link(esm3_mega[MSR_S0_NAME]['dep'], dg_m)),
    ]
    for m_em in esmc_canon_names:
        if esmc_canon[m_em]:
            comps_m_dep.append((m_em, apply_link(esmc_canon[m_em]['dep'], dg_m)))
    for cname, ks, km in (
        ('SPURS', 'spurs', 'spursm'),
        ('MutateEverything', 'me1', 'me2'),
        ('ThermoMPNN', 'tmpnn', 'tmpnnd'),
    ):
        if ks in fr_m.preds and km in fr_m.preds:
            comps_m_dep.append((cname, deployed_arr(fr_m, ks, km)))
    for m_zs in ZERO_SHOT_ESM_FAMILY_MODELS:
        if esm3_mega[m_zs]:
            comps_m_dep.append((m_zs, esm3_mega[m_zs]['dep']))
    for cname, k in (
        ('UniStab', 'unistab'),
        ('GeoDDG-3D', 'geoddg'),
        ('Rosetta', 'rosetta'),
        ('DDGemb', 'ddgemb'),
        ('DDMut', 'ddmut'),
        ('ESMtherm', 'esmtherm'),
        ('ESM3ΔG', 'esm3dg'),
        ('IFUM (WT backbone)', 'ifum_wt'),
        ('IFUM (ESMFold)', 'ifum_esmfold'),
        ('ProteinMPNN', 'pmpnn'),
        ('ProSST', 'prosst'),
    ):
        if k in fr_m.preds:
            comps_m_dep.append((cname, fr_m.preds[k]))
    for sub, m_sub in [
        ('per_domain_mean_spearman_overall', use_m),
        ('per_domain_mean_spearman_singles', use_m & (n_mut_m == 1)),
        ('per_domain_mean_spearman_stabilizing', use_m & (y_m > 0)),
        ('per_domain_mean_spearman_destabilizing', use_m & (y_m <= 0)),
    ]:
        rows.extend(eval_per_group_panel(
            fr_m, m_dep_lk, m_dep_un, comps_m_dep, m_sub, 'group',
            section='megascale_s2c', benchmark='MegaScale_mega_splits_test', subset=sub,
        ))

    dbl_m = use_m & (n_mut_m == 2)
    m_cb_un = np.atleast_2d(fr_m.preds['msrp0:comb'])
    m_cb_lk = apply_link(m_cb_un, dg_m)
    m_wt_un = np.atleast_2d(fr_m.preds['msrp0:wt'])
    m_wt_lk = apply_link(m_wt_un, dg_m)
    comps_m_epi = [
        ('ESM-MSR σ=0.5', apply_link(fr_m.preds['msrp0@0.5:comb'], dg_m)),
        (MSR_S0_NAME, apply_link(esm3_mega[MSR_S0_NAME]['comb'], dg_m)),
    ] + [
        (m_em, apply_link(esmc_canon[m_em]['comb'], dg_m))
        for m_em in esmc_canon_names if esmc_canon[m_em]
    ] + [
        (cname, fr_m.preds[k])
        for cname, k in (
            ('SPURS', 'spursm'),
            ('MutateEverything', 'me2'),
            ('ThermoMPNN', 'tmpnnd'),
            ('UniStab', 'unistab'),
            ('GeoDDG-3D', 'geoddg'),
            ('Rosetta', 'rosetta'),
            ('DDGemb', 'ddgemb'),
            ('DDMut', 'ddmut'),
            ('ESMtherm', 'esmtherm'),
            ('ESM3ΔG', 'esm3dg'),
            ('IFUM (WT backbone)', 'ifum_wt'),
            ('IFUM (ESMFold)', 'ifum_esmfold'),
            ('ProteinMPNN', 'pmpnn'),
        )
        if k in fr_m.preds
    ] + [(m_zs, esm3_mega[m_zs]['comb']) for m_zs in ZERO_SHOT_ESM_FAMILY_MODELS if esm3_mega[m_zs]]
    ctx_mega = load_ctx_preds(fr_m, 'mega_splits-test', 'FINAL_p0_mega')
    if ctx_mega is not None:
        comps_m_epi.insert(0, ('ESM-MSR ctx ctrl', apply_link(ctx_mega, dg_m)))
    comps_m_add = [
        ('ESM-MSR σ=0.5', apply_link(fr_m.preds['msrp0@0.5:wt+'], dg_m)),
        (MSR_S0_NAME, apply_link(esm3_mega[MSR_S0_NAME]['wt+'], dg_m)),
    ] + [
        (m_em, apply_link(esmc_canon[m_em]['wt+'], dg_m))
        for m_em in esmc_canon_names if esmc_canon[m_em]
    ] + [
        (cname, fr_m.preds[k])
        for cname, k in (
            ('SPURS', 'spurs'),
            ('MutateEverything', 'me1'),
            ('ThermoMPNN', 'tmpnn'),
            ('UniStab', 'unistab+'),
            ('GeoDDG-3D', 'geoddg+'),
            ('Rosetta', 'rosetta+'),
            ('DDGemb', 'ddgemb+'),
            ('DDMut', 'ddmut+'),
            ('ESMtherm', 'esmtherm+'),
            ('ESM3ΔG', 'esm3dg+'),
            ('IFUM (WT backbone)', 'ifum_wt+'),
            ('IFUM (ESMFold)', 'ifum_esmfold+'),
            ('ProteinMPNN', 'pmpnn+'),
            ('ProSST', 'prosst'),
        )
        if k in fr_m.preds
    ] + [(m_zs, esm3_mega[m_zs]['wt+']) for m_zs in ZERO_SHOT_ESM_FAMILY_MODELS if esm3_mega[m_zs]]
    rows.extend(eval_per_group_panel(
        fr_m, m_cb_lk, m_cb_un, comps_m_epi, dbl_m, 'group',
        section='megascale_s2c', benchmark='MegaScale_mega_splits_test_doubles', subset='per_domain_mean_spearman_epistatic',
    ))
    rows.extend(eval_per_group_panel(
        fr_m, m_wt_lk, m_wt_un, comps_m_add, dbl_m, 'group',
        section='megascale_s2c', benchmark='MegaScale_mega_splits_test_doubles', subset='per_domain_mean_spearman_additive',
    ))
    return rows


# ---- Epistasis S3a & S3b ----
def compute_s3_epistasis(skip_s3a_boot: bool = False) -> list[dict]:
    print('[2/5] Computing Tobit-linked S3a (Epistasis Hierarchy) & S3b (Epistasis RMSE & Sign MCC)...')
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    idx = np.flatnonzero(sp['use'].to_numpy(bool))
    y = sp['y'].to_numpy(float)[idx]
    dg = sp['dG_wt'].to_numpy(float)[idx]
    dddg = sp['dddG_ML'].to_numpy(float)[idx]
    ddg_add = sp['ddG_additive_ML'].to_numpy(float)[idx]
    code = sp['code'].astype(str).to_numpy()[idx]
    mut = sp['mut'].astype(str).to_numpy()[idx]
    keys = [EPI_LIB.parse_mut_key(m, c) for m, c in zip(mut, code)]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    keep_gt0 = (st == 'single') | ((st == 'double') & ((dg + ddg_add) > 0))

    base_items = dict(code=code, mut_key=keys, subset_type=st, ddG=y, dddG=dddg, dG_wt=dg)
    base_items_gt0 = {k: (v[keep_gt0] if isinstance(v, np.ndarray) else [x for x, b in zip(v, keep_gt0) if b]) for k, v in base_items.items()}

    wt_un = np.atleast_2d(fr.preds['msrp0:wt'])[:, idx]
    cb_un = np.atleast_2d(fr.preds['msrp0:comb'])[:, idx]
    wt_lk = apply_link(wt_un, dg)
    cb_lk = apply_link(cb_un, dg)

    # S3a (5-level hierarchy) evaluates ALL models on unlinked latent predictions matching Fig. 2d–h,
    # while keeping an explicit 'ESM-MSR (Tobit-linked)' reference row alongside it.
    # S3b (epistasis RMSE & MCC) remains Tobit-linked for ESM-MSR / ESMC-MSR, with 'ESM-MSR (unlinked)' as reference.
    wt05_un = np.atleast_2d(fr.preds['msrp0@0.5:wt'])[:, idx]
    cb05_un = np.atleast_2d(fr.preds['msrp0@0.5:comb'])[:, idx]
    wt05_lk = apply_link(wt05_un, dg)
    cb05_lk = apply_link(cb05_un, dg)
    ctx_full = load_ctx_preds(fr, 'splits_oct06_capped-test', 'FINAL_p0')
    esm3_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM_FAMILY_SI_MODELS}

    # --- S3a model_defs (unlinked latent primary + explicit Tobit-linked reference) ---
    s3a_model_defs = [
        ('ESM-MSR', wt_un, cb_un),
        ('ESM-MSR (Tobit-linked)', wt_lk, cb_lk),
        (MSR_INDEP_NAME, esm3_cap[MSR_INDEP_NAME]['wt'][:, idx], esm3_cap[MSR_INDEP_NAME]['comb'][:, idx]),
        ('ESM-MSR σ=0.5', wt05_un, cb05_un),
        (MSR_S0_NAME, esm3_cap[MSR_S0_NAME]['wt'][:, idx], esm3_cap[MSR_S0_NAME]['comb'][:, idx]),
        (ESMC_MSR_NAME, esm3_cap[ESMC_MSR_NAME]['wt'][:, idx], esm3_cap[ESMC_MSR_NAME]['comb'][:, idx]),
        (ESMC_MSR_S05_NAME, esm3_cap[ESMC_MSR_S05_NAME]['wt'][:, idx], esm3_cap[ESMC_MSR_S05_NAME]['comb'][:, idx]),
        (ESMC6B_MSR_NAME, esm3_cap[ESMC6B_MSR_NAME]['wt'][:, idx], esm3_cap[ESMC6B_MSR_NAME]['comb'][:, idx]),
        (ESMC6B_MSR_S05_NAME, esm3_cap[ESMC6B_MSR_S05_NAME]['wt'][:, idx], esm3_cap[ESMC6B_MSR_S05_NAME]['comb'][:, idx]),
    ]
    if ctx_full is not None:
        s3a_model_defs.append(('ESM-MSR ctx ctrl', wt_un, ctx_full[:, idx]))
    ext_comp_defs = [
        ('SPURS-multi', np.atleast_2d(fr.preds['spurs'])[:, idx], np.atleast_2d(fr.preds['spursm'])[:, idx]),
        ('MutateEverything Stage 2', np.atleast_2d(fr.preds['me1'])[:, idx], np.atleast_2d(fr.preds['me2'])[:, idx]),
        ('ThermoMPNN-D', np.atleast_2d(fr.preds['tmpnn'])[:, idx], np.atleast_2d(fr.preds['tmpnnd'])[:, idx]),
        ('UniStab', np.atleast_2d(fr.preds['unistab+'])[:, idx], np.atleast_2d(fr.preds['unistab'])[:, idx]),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg+'])[:, idx], np.atleast_2d(fr.preds['geoddg'])[:, idx]),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta+'])[:, idx], np.atleast_2d(fr.preds['rosetta'])[:, idx]),
        ('DDGemb', np.atleast_2d(fr.preds['ddgemb+'])[:, idx], np.atleast_2d(fr.preds['ddgemb'])[:, idx]),
        ('ESMtherm', np.atleast_2d(fr.preds['esmtherm+'])[:, idx], np.atleast_2d(fr.preds['esmtherm'])[:, idx]),
        ('IFUM (WT backbone)', np.atleast_2d(fr.preds['ifum_wt+'])[:, idx], np.atleast_2d(fr.preds['ifum_wt'])[:, idx]),
        ('IFUM (ESMFold)', np.atleast_2d(fr.preds['ifum_esmfold+'])[:, idx], np.atleast_2d(fr.preds['ifum_esmfold'])[:, idx]),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['wt'][:, idx], esm3_cap[ESM3_SO_NAME]['comb'][:, idx]),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['wt'][:, idx], esm3_cap[ESM3_S_NAME]['comb'][:, idx]),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['wt'][:, idx], esm3_cap[ESM3_M_NAME]['comb'][:, idx]),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['wt'][:, idx], esm3_cap[ESM3_L_NAME]['comb'][:, idx]),
        (ESMC_ZS_NAME, esm3_cap[ESMC_ZS_NAME]['wt'][:, idx], esm3_cap[ESMC_ZS_NAME]['comb'][:, idx]),
        (ESMC6B_ZS_NAME, esm3_cap[ESMC6B_ZS_NAME]['wt'][:, idx], esm3_cap[ESMC6B_ZS_NAME]['comb'][:, idx]),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn+'])[:, idx], np.atleast_2d(fr.preds['pmpnn'])[:, idx]),
    ]
    if 'prosst:comb' in fr.preds and 'prosst' in fr.preds:
        ext_comp_defs.append(('ProSST', np.atleast_2d(fr.preds['prosst'])[:, idx], np.atleast_2d(fr.preds['prosst:comb'])[:, idx]))
    s3a_model_defs.extend(ext_comp_defs)

    # --- S3b model_defs (Tobit-linked primary + explicit unlinked reference) ---
    model_defs = [
        ('ESM-MSR', wt_lk, cb_lk),
        ('ESM-MSR (unlinked)', wt_un, cb_un),
        (MSR_INDEP_NAME, apply_link(esm3_cap[MSR_INDEP_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[MSR_INDEP_NAME]['comb'][:, idx], dg)),
        ('ESM-MSR σ=0.5', wt05_lk, cb05_lk),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[MSR_S0_NAME]['comb'][:, idx], dg)),
        (ESMC_MSR_NAME, apply_link(esm3_cap[ESMC_MSR_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[ESMC_MSR_NAME]['comb'][:, idx], dg)),
        (ESMC_MSR_S05_NAME, apply_link(esm3_cap[ESMC_MSR_S05_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[ESMC_MSR_S05_NAME]['comb'][:, idx], dg)),
        (ESMC6B_MSR_NAME, apply_link(esm3_cap[ESMC6B_MSR_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[ESMC6B_MSR_NAME]['comb'][:, idx], dg)),
        (ESMC6B_MSR_S05_NAME, apply_link(esm3_cap[ESMC6B_MSR_S05_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[ESMC6B_MSR_S05_NAME]['comb'][:, idx], dg)),
    ]
    if ctx_full is not None:
        ctx_cb_lk = apply_link(ctx_full[:, idx], dg)
        model_defs.append(('ESM-MSR ctx ctrl', wt_lk, ctx_cb_lk))
    model_defs.extend(ext_comp_defs)

    # Point metrics + tables for all models in model_defs (S3b)
    rows: list[dict] = []
    dpred_by_model: dict[str, np.ndarray] = {}
    sat_pred_by_model: dict[str, np.ndarray] = {}
    sat_true_ref: np.ndarray | None = None

    emit_full_set = {
        'ESM-MSR', 'ESM-MSR (unlinked)', 'ESM-MSR (Tobit-linked)', 'ESM-MSR σ=0.5', 'ESM-MSR ctx ctrl',
        'UniStab', 'DDGemb', 'ESMtherm', 'IFUM (WT backbone)', 'IFUM (ESMFold)',
        MSR_INDEP_NAME, MSR_S0_NAME, ESM3_SO_NAME, ESM3_S_NAME, ESM3_M_NAME, ESM3_L_NAME,
        ESMC_ZS_NAME, ESMC_MSR_NAME, ESMC_MSR_S05_NAME, ESMC6B_ZS_NAME, ESMC6B_MSR_NAME, ESMC6B_MSR_S05_NAME,
    }
    s3a_metric_map = [
        ('naive', 'naive_rho', 'naive_rho (all_doubles)'),
        ('beyond', 'beyond_rho', 'beyond_rho (all_doubles)'),
        ('line', 'line_rho', 'line_rho (all_doubles)'),
        ('cmag_all', 'cell_mag_pooled', 'cell_mag_pooled (all_doubles)'),
        ('cmag_gt0', 'cell_mag_pooled_sub0', 'cell_mag_pooled_sub0 (dG_add_gt0)'),
    ]

    if not skip_s3a_boot:
        s3a_tbls_by_model: dict[str, list] = {}
        for mname, W, C in s3a_model_defs:
            n_s = min(W.shape[0], C.shape[0])
            tbl_list = []
            acc = {k: [] for k in ('naive', 'beyond', 'line', 'cmag_all', 'cmag_gt0', 'r_all', 'rm_all')}
            for s in range(n_s):
                items = dict(base_items, wt=W[s], mt=C[s], comb=C[s])
                tbl = E.Table(items, None, heads=('comb', 'add'))
                tbl_list.append(tbl)
                res = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
                dp = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
                dt = tbl.dddG
                acc['naive'].append(res['naive_rho'])
                acc['beyond'].append(res['beyond_rho'])
                acc['line'].append(res['line_rho'])
                acc['cmag_all'].append(res['cell_mag_pooled'])
                acc['cmag_gt0'].append(res['cell_mag_pooled_sub0'])
                acc['r_all'].append(safe_pearson(dp, dt))
                acc['rm_all'].append(safe_rmse(dp, dt))
            s3a_tbls_by_model[mname] = tbl_list
            for mk, _, sub_lbl in s3a_metric_map:
                rows.append(_row(
                    'epistasis_s3a', 'MegaScale_epistasis_5level_hierarchy', sub_lbl, mname,
                    val=float(np.mean(acc[mk])), val_sd=seed_sd(acc[mk]),
                    r=float(np.mean(acc['r_all'])), r_sd=seed_sd(acc['r_all']),
                    rmse=float(np.mean(acc['rm_all'])), rmse_sd=seed_sd(acc['rm_all']),
                    n_seeds=n_s, B=B_EPI_HIER, is_unlinked=False,
                ))

        from pipelines import p06_epistasis_hierarchy as p06
        tbl_by_ms = {(mname, s_i): t for mname, _, _ in s3a_model_defs for s_i, t in enumerate(s3a_tbls_by_model[mname])}
        boot_m_specs = [(mname, mname, 'comb') for mname, _, _ in s3a_model_defs]
        _, s3a_reps_arr, s3a_mnames = p06._fast_boot_epistasis_models(
            tbl_by_ms, boot_m_specs, B=B_EPI_HIER, seed=77, jobs=6,
        )
        m_to_idx = {mname: i for i, (mname, _, _) in enumerate(s3a_model_defs)}
        k_to_idx = {k: i for i, k in enumerate(s3a_mnames)}
        msr_i = m_to_idx['ESM-MSR']
        for mname, _, _ in s3a_model_defs:
            if mname == 'ESM-MSR':
                continue
            ci = m_to_idx[mname]
            for _, ek, sub_lbl in s3a_metric_map:
                ki = k_to_idx[ek]
                p_s3a = one_sided_p(s3a_reps_arr[:, msr_i, ki] - s3a_reps_arr[:, ci, ki])
                for rr in rows:
                    if rr['section'] == 'epistasis_s3a' and rr['subset'] == sub_lbl and rr['model'] == mname:
                        rr['p_one_sided'] = p_s3a
                        rr['B'] = B_EPI_HIER

    tbl_ref = None
    for mname, W, C in model_defs:
        n_s = min(W.shape[0], C.shape[0])
        dps = []
        sat_ps = []
        acc = {k: [] for k in ('r_all', 'rm_all', 'r_gt0', 'rm_gt0', 'mcc_raw', 'mcc_sat')}
        for s in range(n_s):
            items = dict(base_items, wt=W[s], mt=C[s], comb=C[s])
            tbl = E.Table(items, None, heads=('comb', 'add'))
            if tbl_ref is None:
                tbl_ref = tbl
            dp = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
            dps.append(dp)
            dt = tbl.dddG
            gt0 = tbl.x > 0
            ym_s, yp_s = EPI_LIB.beyond_per_domain(tbl, 'comb')
            if sat_true_ref is None:
                sat_true_ref = ym_s
            sat_ps.append(yp_s)
            acc['r_all'].append(safe_pearson(dp, dt))
            acc['rm_all'].append(safe_rmse(dp, dt))
            acc['r_gt0'].append(safe_pearson(dp[gt0], dt[gt0]))
            acc['rm_gt0'].append(safe_rmse(dp[gt0], dt[gt0]))
            acc['mcc_raw'].append(safe_mcc(dp > 0, dt > 0))
            ok_s = np.isfinite(ym_s) & np.isfinite(yp_s)
            acc['mcc_sat'].append(safe_mcc(yp_s[ok_s] > 0, ym_s[ok_s] > 0))
        dpred_by_model[mname] = np.vstack(dps)
        sat_pred_by_model[mname] = np.vstack(sat_ps)

        if mname != 'ESM-MSR (Tobit-linked)':
            is_un = (mname == 'ESM-MSR (unlinked)')
            rows.append(_row('epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'all_doubles', mname,
                             val=float(np.mean(acc['rm_all'])), val_sd=seed_sd(acc['rm_all']),
                             r=float(np.mean(acc['r_all'])), r_sd=seed_sd(acc['r_all']),
                             rmse=float(np.mean(acc['rm_all'])), rmse_sd=seed_sd(acc['rm_all']),
                             n_seeds=n_s, is_unlinked=is_un))
            rows.append(_row('epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'dG_add_gt0', mname,
                             val=float(np.mean(acc['rm_gt0'])), val_sd=seed_sd(acc['rm_gt0']),
                             r=float(np.mean(acc['r_gt0'])), r_sd=seed_sd(acc['r_gt0']),
                             rmse=float(np.mean(acc['rm_gt0'])), rmse_sd=seed_sd(acc['rm_gt0']),
                             n_seeds=n_s, is_unlinked=is_un))
            rows.append(_row('epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', mname,
                             val=float(np.mean(acc['mcc_raw'])), val_sd=seed_sd(acc['mcc_raw']),
                             n_seeds=n_s, is_unlinked=is_un))
            rows.append(_row('epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', mname,
                             val=float(np.mean(acc['mcc_sat'])), val_sd=seed_sd(acc['mcc_sat']),
                             n_seeds=n_s, is_unlinked=is_un))

    # Paired domain-cluster x seed bootstrap for S3b
    dt_all = tbl_ref.dddG
    gt0_mask = tbl_ref.x > 0
    dg_id = np.asarray(tbl_ref.lib, dtype=int)
    n_dg = int(dg_id.max()) + 1

    rng = np.random.default_rng(77)
    gw = rng.multinomial(n_dg, np.full(n_dg, 1.0 / n_dg), size=B_BOOT).astype(float)
    sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0

    comp_s3b = [mname for mname, _, _ in model_defs if mname != 'ESM-MSR']
    for sub_k, mask_s in (('all_doubles', np.ones(len(dt_all), bool)), ('dG_add_gt0', gt0_mask)):
        dt_s = dt_all[mask_s]
        dg_s = dg_id[mask_s]
        cnt_d = np.bincount(dg_s, minlength=n_dg).astype(float)
        tot_n = gw @ cnt_d

        def boot_rmse(dp_arr: np.ndarray) -> np.ndarray:
            dp_s = dp_arr[:, mask_s]
            n_s = dp_s.shape[0]
            sse_ds = np.zeros((n_dg, n_s), dtype=float)
            for s in range(n_s):
                np.add.at(sse_ds[:, s], dg_s, (dp_s[s] - dt_s) ** 2)
            sse_bs = gw @ sse_ds
            rmse_bs = np.sqrt(sse_bs / np.maximum(tot_n[:, None], 1.0))
            return np.sum(rmse_bs * sw3, axis=1) if n_s == 3 else rmse_bs[:, 0]

        reps_msr = boot_rmse(dpred_by_model['ESM-MSR'])
        for mname in comp_s3b:
            reps_c = boot_rmse(dpred_by_model[mname])
            p_v = one_sided_p(reps_c - reps_msr)
            for rr in rows:
                if rr['section'] == 'epistasis_s3b_rmse' and rr['subset'] == sub_k and rr['model'] == mname:
                    rr['p_one_sided'] = p_v

    # Paired bootstrap for raw & sat_corrected MCC
    def _boot_mcc_for(pred_dict: dict[str, np.ndarray], tpos: np.ndarray, sub_lbl: str):
        def boot_mcc(dp_arr: np.ndarray) -> np.ndarray:
            n_s = dp_arr.shape[0]
            tp_ds = np.zeros((n_dg, n_s)); tn_ds = np.zeros((n_dg, n_s))
            fp_ds = np.zeros((n_dg, n_s)); fn_ds = np.zeros((n_dg, n_s))
            for s in range(n_s):
                ok = np.isfinite(dp_arr[s]) & np.isfinite(tpos)
                ppos = dp_arr[s] > 0
                np.add.at(tp_ds[:, s], dg_id[ok], (ppos[ok] & tpos[ok]).astype(float))
                np.add.at(tn_ds[:, s], dg_id[ok], ((~ppos[ok]) & (~tpos[ok])).astype(float))
                np.add.at(fp_ds[:, s], dg_id[ok], (ppos[ok] & (~tpos[ok])).astype(float))
                np.add.at(fn_ds[:, s], dg_id[ok], ((~ppos[ok]) & tpos[ok]).astype(float))
            tp = gw @ tp_ds; tn = gw @ tn_ds; fp = gw @ fp_ds; fn = gw @ fn_ds
            den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            mcc_bs = np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0)
            return np.sum(mcc_bs * sw3, axis=1) if n_s == 3 else mcc_bs[:, 0]

        mcc_msr = boot_mcc(pred_dict['ESM-MSR'])
        for mname in comp_s3b:
            p_m = one_sided_p(mcc_msr - boot_mcc(pred_dict[mname]))
            for rr in rows:
                if rr['section'] == 'epistasis_s3b_mcc' and rr['subset'] == sub_lbl and rr['model'] == mname:
                    rr['p_one_sided'] = p_m

    _boot_mcc_for(dpred_by_model, dt_all > 0, 'epistasis_sign_MCC_raw_dddG_gt0')
    _boot_mcc_for(sat_pred_by_model, sat_true_ref > 0, 'epistasis_sign_MCC_saturation_corrected_r_gt0')

    return rows


def compute_s4c_megascale_rmse() -> list[dict]:
    print('[3/5] Computing Tobit-linked S4c (MegaScale pooled raw RMSE)...')
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    ok = sp['use'].to_numpy(bool)
    y = sp['y'].to_numpy(float)[ok]
    dg = sp['dG_wt'].to_numpy(float)[ok]
    grps = sp['group'].astype(str).to_numpy()[ok]
    uniq_g = sorted(np.unique(grps))
    n_g = len(uniq_g)
    gid = np.array([uniq_g.index(g) for g in grps], dtype=int)

    msr_un = deployed_arr(fr, 'msrp0:wt', 'msrp0:comb')[:, ok]
    msr_lk = apply_link(msr_un, dg)
    msr_cb_lk = apply_link(np.atleast_2d(fr.preds['msrp0:comb'])[:, ok], dg)
    msr_wt_lk = apply_link(np.atleast_2d(fr.preds['msrp0:wt'])[:, ok], dg)
    esm3_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM_FAMILY_SI_MODELS}

    comps = [
        ('ESM-MSR Dual-View (incl. singles)', msr_cb_lk),
        ('ESM-MSR (WT-view only)', msr_wt_lk),
        (MSR_INDEP_NAME, apply_link(esm3_cap[MSR_INDEP_NAME]['dep'][:, ok], dg)),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['dep'][:, ok], dg)),
        (ESMC_MSR_NAME, apply_link(esm3_cap[ESMC_MSR_NAME]['dep'][:, ok], dg)),
        (ESMC_MSR_S05_NAME, apply_link(esm3_cap[ESMC_MSR_S05_NAME]['dep'][:, ok], dg)),
        (ESMC6B_MSR_NAME, apply_link(esm3_cap[ESMC6B_MSR_NAME]['dep'][:, ok], dg)),
        (ESMC6B_MSR_S05_NAME, apply_link(esm3_cap[ESMC6B_MSR_S05_NAME]['dep'][:, ok], dg)),
        ('SPURS', deployed_arr(fr, 'spurs', 'spursm')[:, ok]),
        ('MutateEverything', deployed_arr(fr, 'me1', 'me2')[:, ok]),
        ('ThermoMPNN', deployed_arr(fr, 'tmpnn', 'tmpnnd')[:, ok]),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg'])[:, ok]),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta'])[:, ok]),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['dep'][:, ok]),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['dep'][:, ok]),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['dep'][:, ok]),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['dep'][:, ok]),
        (ESMC_ZS_NAME, esm3_cap[ESMC_ZS_NAME]['dep'][:, ok]),
    ]

    rng = np.random.default_rng(101)
    gw = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B_BOOT).astype(float)
    sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
    cnt_g = np.bincount(gid, minlength=n_g).astype(float)
    tot_n = gw @ cnt_g

    def boot_pooled_rmse(P: np.ndarray):
        n_s = P.shape[0]
        per_s = [float(np.sqrt(np.mean((P[s] - y) ** 2))) for s in range(n_s)]
        pt = float(np.mean(per_s))
        sd = seed_sd(per_s)
        sse_gs = np.zeros((n_g, n_s), dtype=float)
        for s in range(n_s):
            np.add.at(sse_gs[:, s], gid, (P[s] - y) ** 2)
        rmse_bs = np.sqrt((gw @ sse_gs) / np.maximum(tot_n[:, None], 1.0))
        reps = np.sum(rmse_bs * sw3, axis=1) if n_s == 3 else rmse_bs[:, 0]
        return pt, sd, n_s, reps

    pt_lk, sd_lk, ns_lk, rep_lk = boot_pooled_rmse(msr_lk)
    pt_un, sd_un, ns_un, rep_un = boot_pooled_rmse(msr_un)

    rows = [
        _row('thermo_rmse_s4c', 'tsuboyama_capped_test', 'rmse_raw', 'ESM-MSR', val=pt_lk, val_sd=sd_lk, rmse=pt_lk, rmse_sd=sd_lk, n_seeds=ns_lk),
        _row('thermo_rmse_s4c', 'tsuboyama_capped_test', 'rmse_raw', 'ESM-MSR (unlinked)', val=pt_un, val_sd=sd_un, rmse=pt_un, rmse_sd=sd_un, p=one_sided_p(rep_un - rep_lk), n_seeds=ns_un, is_unlinked=True),
    ]
    for cname, carr in comps:
        pt_c, sd_c, ns_c, rep_c = boot_pooled_rmse(carr)
        rows.append(_row('thermo_rmse_s4c', 'tsuboyama_capped_test', 'rmse_raw', cname, val=pt_c, val_sd=sd_c, rmse=pt_c, rmse_sd=sd_c, p=one_sided_p(rep_c - rep_lk), n_seeds=ns_c))
    return rows


def compute_s4_ctx_ptmul() -> list[dict]:
    print('[3b/6] Computing context-control stats for S4 (PTMUL & PTMUL-D) and S4c (PTMUL RMSE)...')
    rows: list[dict] = []
    for bm_lbl, ds_key, folder in (('PTMUL', 'ptmul', 'PTMUL'), ('PTMUL-D', 'ptmuld', 'ptmuld'), ('M1261', 'm1261', 'm1261')):
        fr = load_frame(ds_key)
        ctx = load_ctx_preds(fr, folder, 'FINAL_p0')
        if ctx is None:
            print(f'  [skip] no final_ctx predictions for {folder}')
            continue
        sp = fr.spine
        ok = sp['use'].to_numpy(bool)
        y = sp['y'].to_numpy(float)[ok]
        msr = np.atleast_2d(fr.preds['msrp0:comb'])[:, ok]
        ctx_ok = np.atleast_2d(ctx)[:, ok]
        n_s = min(msr.shape[0], ctx_ok.shape[0])
        rho_s = [safe_spearman(ctx_ok[s], y) for s in range(n_s)]
        r_s = [safe_pearson(ctx_ok[s], y) for s in range(n_s)]
        rm_s = [safe_rmse(ctx_ok[s], y) for s in range(n_s)]
        rho_c, rho_sd = float(np.mean(rho_s)), seed_sd(rho_s)
        r_c, r_sd = float(np.mean(r_s)), seed_sd(r_s)
        rm_c, rm_sd = float(np.mean(rm_s)), seed_sd(rm_s)

        # Paired mutation x seed bootstrap (uses global B_BOOT for uniform bootstrap N)
        B_p = B_BOOT
        rng = np.random.default_rng(202)
        n_v = len(y)
        diffs_mut = np.empty(B_p, dtype=float)
        diffs_rmse = np.empty(B_p, dtype=float)
        for b in range(B_p):
            s_draw = rng.integers(0, n_s, size=n_s)
            m_idx = rng.integers(0, n_v, size=n_v)
            rm_m = np.mean([safe_spearman(msr[s, m_idx], y[m_idx]) for s in s_draw])
            rm_c_b = np.mean([safe_spearman(ctx_ok[s, m_idx], y[m_idx]) for s in s_draw])
            diffs_mut[b] = rm_m - rm_c_b
            em_m = np.mean([safe_rmse(msr[s, m_idx], y[m_idx]) for s in s_draw])
            em_c = np.mean([safe_rmse(ctx_ok[s, m_idx], y[m_idx]) for s in s_draw])
            diffs_rmse[b] = em_c - em_m  # lower RMSE is better
        p_mut = one_sided_p(diffs_mut)
        p_rmse = one_sided_p(diffs_rmse)
        rows.append(_row(
            'thermostability_ctx', bm_lbl, 'pooled_spearman_rho', 'ESM-MSR ctx ctrl',
            val=rho_c, val_sd=rho_sd, r=r_c, r_sd=r_sd, rmse=rm_c, rmse_sd=rm_sd,
            p=p_mut, n_seeds=n_s, B=B_p,
        ))
        if ds_key in ('ptmul', 'm1261'):
            rows.append(_row(
                'thermo_rmse_s4c', ds_key, 'rmse_raw', 'ESM-MSR ctx ctrl',
                val=rm_c, val_sd=rm_sd, r=r_c, r_sd=r_sd, rmse=rm_c, rmse_sd=rm_sd,
                p=p_rmse, n_seeds=n_s, B=B_p,
            ))
    return rows


def compute_s5a_unlinked_mgnify_rocklin() -> list[dict]:
    print('[4/6] Computing strictly Per-WT (>=10) MGnify & Rocklin stats (ALL models, deployed mixture, SDs, B=1,000)...')
    from msr_analysis.mgnify import load_mgnify
    from msr_analysis.stats import boot_domain_seeds
    from pipelines import p04_mgnify_rocklin as p04
    rows: list[dict] = []
    for run, src, bm, seed in (
        ('all', 'mgnify', 'MGnify_heldout_per_wt', 81),
        ('rdenovo', 'rocklin_denovo', 'Rocklin_designs_heldout_per_wt', 82),
    ):
        cfg = dict(run=run, src=src)
        d_df, preds_all = p04._prepare_heldout_models(cfg)
        if 'ESM3dG' in preds_all:
            preds_all['ESM3ΔG'] = preds_all.pop('ESM3dG')
        uids = pd.Index(d_df['id'].astype(str))
        y = d_df['y'].to_numpy(float)
        dg_m = d_df['dG_wt'].to_numpy(float)
        is_single = (d_df['n_mut'].to_numpy(int) == 1)
        code, uniq = pd.factorize(d_df['code_wt'].astype(str))
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        cnt = np.bincount(code, minlength=n_uniq)
        big = cnt >= p04.MIN_VARIANTS
        n_big = int(big.sum())

        # ProSST canonical WT-view on both MGnify and Rocklin (100% coverage; matching Main Fig. 3b & S5a3-S5a5)
        prosst_wt = p04._read_chunks('prosst', None, src, 'prosst')
        if prosst_wt is not None:
            preds_all['ProSST'] = ('WT-view (additive)', [prosst_wt.reindex(uids.to_numpy()).to_numpy(float)], [])

        # Build unified model dict -> (raw_2d, obs_2d, wt_fallback)
        # Tobit-trained models use Tobit-linked obs_2d for per-WT Pearson r & RMSE (within-WT Spearman rho is invariant)
        model_preds: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
        for mn, (_ro, P_raw, _P_pool) in preds_all.items():
            if mn.startswith('_') or mn in ('ESM-MSR', 'ESM-MSR σ=0.5'):
                continue
            arr = np.vstack([np.asarray(p, dtype=float) for p in P_raw])
            if np.isfinite(arr).mean() < 0.999:
                continue
            model_preds[mn] = (arr, arr, False)

        # Deployed ESM-MSR, Dual-view always, WT-view only, unlinked, and σ=0.5
        fr_p0 = load_mgnify(run=run, sigma=1.0, heldout=True)
        m_p0 = fr_p0.spine['use'].to_numpy(bool)
        wt_p0 = np.atleast_2d(fr_p0.preds['wt'])[:, m_p0].astype(float)
        cb_p0 = np.atleast_2d(fr_p0.preds['comb'])[:, m_p0].astype(float)
        dep_p0 = np.where(is_single[None, :], wt_p0, cb_p0)
        model_preds['ESM-MSR'] = (dep_p0, apply_link(dep_p0, dg_m), False)
        model_preds['ESM-MSR (unlinked)'] = (dep_p0, dep_p0, False)
        model_preds[MSR_DUAL_ALWAYS_NAME] = (cb_p0, apply_link(cb_p0, dg_m), False)
        model_preds[MSR_WT_ONLY_NAME] = (wt_p0, apply_link(wt_p0, dg_m), False)

        fr_p05 = load_mgnify(run=run, sigma=0.5, heldout=True)
        m_p05 = fr_p05.spine['use'].to_numpy(bool)
        wt_p05 = np.atleast_2d(fr_p05.preds['wt'])[:, m_p05].astype(float)
        cb_p05 = np.atleast_2d(fr_p05.preds['comb'])[:, m_p05].astype(float)
        dep_p05 = np.where(is_single[None, :], wt_p05, cb_p05)
        model_preds['ESM-MSR σ=0.5'] = (dep_p05, apply_link(dep_p05, dg_m), False)

        # ESM3/ESMC family + indep. mask. + 4 ESMC-MSR variants + UniStab
        for mname in ALL_ESM_FAMILY_SI_MODELS:
            arr2d, meta = load_mgnify_rocklin_pred_2d(
                mname, src, uids, mode='deployed', is_single=is_single, return_meta=True
            )
            if arr2d is None or not np.isfinite(arr2d).all():
                continue
            obs2d = apply_link(arr2d, dg_m) if mname in TOBIT_LINKED_SI_MODELS else arr2d
            model_preds[mname] = (arr2d, obs2d, bool(meta.get('wt_fallback', False)))

        u_arr = load_unistab_mgnify_rocklin(src, uids)
        if u_arr is not None and np.isfinite(u_arr).all():
            model_preds['UniStab'] = (u_arr[None, :], u_arr[None, :], False)

        scaf_counts = np.random.default_rng(seed).multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B_BOOT).astype(float)
        sw_cache: dict[tuple[str, int], np.ndarray] = {}
        pt_wt, sd_wt, rep_wt = {}, {}, {}
        r_wt, r_sd_wt, rm_wt, rm_sd_wt, n_seeds_map, fb_map = {}, {}, {}, {}, {}, {}

        for mn, (P_raw, P_obs, wt_fb) in model_preds.items():
            ns = P_raw.shape[0]
            V_rho = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, P_raw[s], y)[big] for s in range(ns)])
            V_r = np.column_stack([per_group_pearson_vec(code, n_uniq, P_obs[s], y)[big] for s in range(ns)])
            V_rm = np.column_stack([per_group_rmse_vec(code, n_uniq, P_obs[s], y)[big] for s in range(ns)])
            ok_rho = np.isfinite(V_rho).all(axis=1)
            if not ok_rho.any():
                continue
            V_use = np.where(ok_rho[:, None], V_rho, np.nan)
            if ns > 1:
                fam = model_family_for_seed_pairing(mn)
                if (fam, ns) not in sw_cache:
                    sw_cache[(fam, ns)] = seed_weights_for_family(fam, ns, B_BOOT, base_seed=seed * 19 + 3)
                sw_d = {ns: sw_cache[(fam, ns)]}
            else:
                sw_d = None
            _, reps_s = boot_domain_seeds(V_use, B=B_BOOT, counts=scaf_counts, seed_weights=sw_d)
            per_s_rho = [float(np.nanmean(V_use[:, s])) for s in range(ns)]
            per_s_r = [float(np.nanmean(V_r[:, s])) for s in range(ns)]
            per_s_rm = [float(np.nanmean(V_rm[:, s])) for s in range(ns)]
            pt_wt[mn] = float(np.mean(per_s_rho))
            sd_wt[mn] = seed_sd(per_s_rho)
            r_wt[mn] = float(np.mean(per_s_r))
            r_sd_wt[mn] = seed_sd(per_s_r)
            rm_wt[mn] = float(np.mean(per_s_rm))
            rm_sd_wt[mn] = seed_sd(per_s_rm)
            rep_wt[mn] = reps_s
            n_seeds_map[mn] = ns
            fb_map[mn] = wt_fb

        if 'ESM-MSR' not in rep_wt:
            continue
        msr_reps = rep_wt['ESM-MSR']
        for mn in pt_wt:
            if mn in ('ESM-MSR', 'ESM-MSR (unlinked)'):
                p_v, ci_lo, ci_hi = np.nan, np.nan, np.nan
            else:
                d_wt = msr_reps - rep_wt[mn]
                p_v = one_sided_p(d_wt)
                ci_lo, ci_hi = delta_ci95(d_wt)
            rows.append(_row(
                'ood_s5a_per_wt', bm, 'per_wt_mean_spearman_rho', mn,
                val=pt_wt[mn], val_sd=sd_wt[mn],
                r=r_wt[mn], r_sd=r_sd_wt[mn],
                rmse=rm_wt[mn], rmse_sd=rm_sd_wt[mn],
                p=p_v, ci95_lo=ci_lo, ci95_hi=ci_hi,
                n_seeds=n_seeds_map[mn], B=B_BOOT,
                is_unlinked=(mn == 'ESM-MSR (unlinked)'),
                wt_fallback=fb_map[mn],
            ))
    return rows


def compute_s6b_megascale_singles() -> list[dict]:
    print('[5/6] Computing Tobit-linked & unlinked Pool r & RMSE (plus unlinked screening rates) for S6b (MegaScale Singles no-Cys)...')
    from msr_analysis import screening as scr_core
    fr = load_frame('tsuboyama_capped_test')
    sp = fr.spine
    ok = sp['use'].to_numpy(bool)
    n1 = (sp['n_mut'].to_numpy(int) == 1)
    to_cys = np.array([any(part.endswith('C') for part in str(m).split(':')) for m in sp['mut']], dtype=bool)
    m = ok & n1 & (~to_cys)
    y = sp['y'].to_numpy(float)[m]
    dg = sp['dG_wt'].to_numpy(float)[m]
    g_ok = sp['group'].astype(str).to_numpy()[m]

    def _pool_stats(P: np.ndarray):
        ns = P.shape[0]
        rs = [safe_pearson(P[s], y) for s in range(ns)]
        rms = [safe_rmse(P[s], y) for s in range(ns)]
        return float(np.mean(rs)), seed_sd(rs), float(np.mean(rms)), seed_sd(rms), ns

    wt_un = np.atleast_2d(fr.preds['msrp0:wt'])[:, m]
    wt_lk = apply_link(wt_un, dg)
    cb_un = np.atleast_2d(fr.preds['msrp0:comb'])[:, m]
    cb_lk = apply_link(cb_un, dg)
    r_lk, r_lk_sd, rm_lk, rm_lk_sd, ns_lk = _pool_stats(wt_lk)
    r_un, r_un_sd, rm_un, rm_un_sd, ns_un = _pool_stats(wt_un)
    r_cb, r_cb_sd, rm_cb, rm_cb_sd, ns_cb = _pool_stats(cb_lk)

    out = [
        _row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR', r=r_lk, r_sd=r_lk_sd, rmse=rm_lk, rmse_sd=rm_lk_sd, n_seeds=ns_lk),
        _row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR (unlinked)', r=r_un, r_sd=r_un_sd, rmse=rm_un, rmse_sd=rm_un_sd, n_seeds=ns_un, is_unlinked=True),
        _row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR Dual-View (incl. singles)', r=r_cb, r_sd=r_cb_sd, rmse=rm_cb, rmse_sd=rm_cb_sd, n_seeds=ns_cb),
    ]
    if 'msrp0@0.5:wt' in fr.preds:
        s05_lk = apply_link(np.atleast_2d(fr.preds['msrp0@0.5:wt'])[:, m], dg)
        r_s05, r_s05_sd, rm_s05, rm_s05_sd, ns_s05 = _pool_stats(s05_lk)
        out.append(_row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR σ=0.5', r=r_s05, r_sd=r_s05_sd, rmse=rm_s05, rmse_sd=rm_s05_sd, n_seeds=ns_s05))
    # Also compute full hit/recovery rates + paired p-values for ESM-MSR (unlinked) on MegaScale Singles no-Cys
    ks_curve = (1, 3, 5, 10, 20, 50, 100)
    curve_mats: dict[str, dict[int, tuple[list[str], np.ndarray, np.ndarray]]] = {
        'hit_rate_gt_0.5': {},
        'P_at_least_one_hit': {},
    }
    for K in ks_curve:
        tabs_lk = [scr_core.per_protein_table(g_ok, wt_lk[s], y, K, 0.5, compute_random=False).set_index('group') for s in range(wt_lk.shape[0])]
        tabs_un = [scr_core.per_protein_table(g_ok, wt_un[s], y, K, 0.5, compute_random=False).set_index('group') for s in range(wt_un.shape[0])]
        g_comm = sorted(set.intersection(*(set(t.index) for t in tabs_lk + tabs_un)))
        rng = np.random.default_rng(7900 + K)
        for col_k, met_lbl in (('hit', 'hit_rate_gt_0.5'), ('rec', 'P_at_least_one_hit')):
            if col_k == 'rec':
                hits_arr = tabs_lk[0].reindex(g_comm)['hits'].to_numpy(float)
                g_use = [g for g, h in zip(g_comm, hits_arr) if h > 0]
            else:
                g_use = g_comm
            am = np.column_stack([t.reindex(g_use)[col_k].to_numpy(float) for t in tabs_lk])
            au = np.column_stack([t.reindex(g_use)[col_k].to_numpy(float) for t in tabs_un])
            curve_mats[met_lbl][K] = (g_use, am, au)
            if K not in (1, 10, 50) or (col_k == 'rec' and K == 1):
                continue
            n_d = len(g_use)
            gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B_BOOT).astype(float) / n_d
            sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
            rm = np.einsum('bd,ds,bs->b', gw, am, sw3)
            ru = np.einsum('bd,ds,bs->b', gw, au, sw3)
            per_s_u = np.nanmean(au, axis=0)
            out.append(_row(
                'screening_s6b_rates', 'Figure4b_MegaScale_singles_nocys', f'{met_lbl}@K={K}',
                'ESM-MSR (unlinked)', val=float(np.mean(per_s_u)), val_sd=seed_sd(per_s_u),
                r=r_un, r_sd=r_un_sd, rmse=rm_un, rmse_sd=rm_un_sd,
                p=one_sided_p(rm - ru), n_seeds=au.shape[1], is_unlinked=True,
            ))
    for met_lbl in ('hit_rate_gt_0.5', 'P_at_least_one_hit'):
        common_g = sorted(set.intersection(*(set(curve_mats[met_lbl][K][0]) for K in ks_curve)))
        if len(common_g) < 2:
            continue
        am_7 = np.mean([
            curve_mats[met_lbl][K][1][[curve_mats[met_lbl][K][0].index(g) for g in common_g]]
            for K in ks_curve
        ], axis=0)
        au_7 = np.mean([
            curve_mats[met_lbl][K][2][[curve_mats[met_lbl][K][0].index(g) for g in common_g]]
            for K in ks_curve
        ], axis=0)
        n_d = len(common_g)
        rng = np.random.default_rng(7900 + (777 if met_lbl == 'hit_rate_gt_0.5' else 888))
        gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B_BOOT).astype(float) / n_d
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
        rm = np.einsum('bd,ds,bs->b', gw, am_7, sw3)
        ru = np.einsum('bd,ds,bs->b', gw, au_7, sw3)
        per_s_u = np.nanmean(au_7, axis=0)
        out.append(_row(
            'screening_s6b_rates', 'Figure4b_MegaScale_singles_nocys', f'{met_lbl}@mean_7_budgets',
            'ESM-MSR (unlinked)', val=float(np.mean(per_s_u)), val_sd=seed_sd(per_s_u),
            r=r_un, r_sd=r_un_sd, rmse=rm_un, rmse_sd=rm_un_sd,
            p=one_sided_p(rm - ru), n_seeds=au_7.shape[1], is_unlinked=True,
        ))
    return out


def main() -> None:
    global B_BOOT, B_EPI_HIER
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (use 10000 for final publication)')
    ap.add_argument('--only', type=str, default='', choices=('', 's2', 's5a', 's6b', 's3a', 's3b'), help='Recompute only one section and patch _tobit_linked_si_overrides.csv')
    args = ap.parse_args()
    B_BOOT = int(args.B)
    B_EPI_HIER = int(args.B)
    if args.only == 's2':
        new_rows = compute_s2_megascale()
        df_old = pd.read_csv(OUT_CSV)
        s2_secs = {'megascale_s2a', 'megascale_s2b', 'megascale_s2c', 'megascale_s2d'}
        df_new = pd.concat([df_old[~df_old['section'].isin(s2_secs)], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} megascale_s2* rows in {OUT_CSV} (total={len(df_new)})')
        return
    if args.only == 's3a':
        all_s3 = compute_s3_epistasis(skip_s3a_boot=False)
        new_rows = [r for r in all_s3 if r['section'] == 'epistasis_s3a']
        df_old = pd.read_csv(OUT_CSV)
        df_new = pd.concat([df_old[df_old['section'] != 'epistasis_s3a'], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} epistasis_s3a rows in {OUT_CSV} (total={len(df_new)})')
        return
    if args.only == 's3b':
        all_s3 = compute_s3_epistasis(skip_s3a_boot=True)
        new_rows = [r for r in all_s3 if r['section'] in ('epistasis_s3b_rmse', 'epistasis_s3b_mcc')]
        df_old = pd.read_csv(OUT_CSV)
        df_new = pd.concat([df_old[~df_old['section'].isin(['epistasis_s3b_rmse', 'epistasis_s3b_mcc'])], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} epistasis_s3b rows in {OUT_CSV} (total={len(df_new)})')
        return
    if args.only == 's5a':
        new_rows = compute_s5a_unlinked_mgnify_rocklin()
        df_old = pd.read_csv(OUT_CSV)
        df_new = pd.concat([df_old[df_old['section'] != 'ood_s5a_per_wt'], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} ood_s5a_per_wt rows in {OUT_CSV} (total={len(df_new)})')
        return
    if args.only == 's6b':
        new_rows = compute_s6b_megascale_singles()
        df_old = pd.read_csv(OUT_CSV)
        df_new = pd.concat([df_old[~df_old['section'].isin(['screening_s6b', 'screening_s6b_rates'])], pd.DataFrame(new_rows)], ignore_index=True)
        atomic_to_csv(df_new, OUT_CSV, index=False)
        print(f'\nUpdated {len(new_rows)} screening_s6b rows in {OUT_CSV} (total={len(df_new)})')
        return
    rows: list[dict] = []
    rows.extend(compute_s2_megascale())
    rows.extend(compute_s3_epistasis())
    rows.extend(compute_s4c_megascale_rmse())
    rows.extend(compute_s4_ctx_ptmul())
    rows.extend(compute_s5a_unlinked_mgnify_rocklin())
    rows.extend(compute_s6b_megascale_singles())
    df = pd.DataFrame(rows)
    atomic_to_csv(df, OUT_CSV, index=False)
    print(f'\nSaved {len(df)} Tobit-linked override/unlinked/ctx rows to {OUT_CSV}')
    print(df.groupby(['section', 'benchmark'])['model'].count().to_string())


if __name__ == '__main__':
    main()
