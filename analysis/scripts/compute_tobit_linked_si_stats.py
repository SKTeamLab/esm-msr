#!/usr/bin/env python3
"""Compute Tobit-linked ESM-MSR (and ESM-MSR sigma=0.5) metrics, paired bootstrap p-values,
and unlinked latent RMSEs across ALL cDNA-proteolysis benchmarks where dG_wt is available:
  - MegaScale capped test: S2a (Overall/Stab/Destab), S2b (Doubles Epi/Add),
    S2d (Backbone/Origin), S3a (5-level Epistasis Hierarchy), S3b (Epistasis RMSE & MCC),
    S4c (MegaScale raw pooled RMSE), S6b (MegaScale Singles Pool r & RMSE).
  - MegaScale full split (mega_splits): S2c (Overall/Stab/Destab & Doubles Epi/Add).
  - Held-out MGnify & Rocklin (S5a): unlinked latent RMSEs (primary ESM-MSR is already Tobit-linked).

Saves to analysis/results/00_supplementary_figs/tables/_tobit_linked_si_overrides.csv.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path('/home/sareeves/playground/esm-msr-devel')
WT_SI = Path(__file__).resolve().parents[2]
OUT_CSV = WT_SI / 'analysis/results/00_supplementary_figs/tables/_tobit_linked_si_overrides.csv'

for _p in (str(WT_SI / 'src'), str(WT_SI / 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from esm_msr import epi_metrics as E  # noqa: E402
from esm_msr.val_stats import tobit_link  # noqa: E402
from msr_analysis import epistasis as EPI_LIB  # noqa: E402
from msr_analysis.data import _align_id, load_frame  # noqa: E402
from msr_analysis.heldout import excluded as heldout_excluded  # noqa: E402
from msr_analysis.tobit import TOBIT  # noqa: E402
from scripts._si_esm3_loaders import (  # noqa: E402
    ALL_ESM3_SI_MODELS,
    ESM3_L_NAME,
    ESM3_M_NAME,
    ESM3_S_NAME,
    ESM3_SO_NAME,
    MSR_S0_NAME,
    ZERO_SHOT_ESM3_MODELS,
    load_mgnify_rocklin_pred,
    load_model_on_frame,
)

H_LINK = tobit_link(**TOBIT)
# NOTE: Pre-publication default is B = 1,000; before final manuscript publication,
# absolutely every bootstrapped table MUST be re-run with --B 10000.
B_BOOT = 1000
B_EPI_HIER = 1000

# Arms trained directly on observed ddG (no Tobit observation model) must NEVER be Tobit-linked.
UNLINKED_ABLATION_ARMS = {'FINAL_p0_mse', 'FINAL_p0_naive', 'FINAL_p0_unlinked'}

# Arm-specific Tobit floor parameters (mu_f, sigma_f) for floor-ablation arms.
ARM_TOBIT_FLOORS: dict[str, tuple[float, float]] = {
    'FINAL_p0_deepfloor': (-1.0, 1.0),
    'FINAL_p0_floor0': (0.0, 0.5),
    'FINAL_p0_bestabl': (0.0, 0.5),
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
        f = ROOT / 'final_ctx/predictions' / folder / 'final_checkpoints' / fam / f's{s}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv'
        if not f.exists():
            f = ROOT / 'final_ctx' / folder / 'final_checkpoints' / fam / f's{s}' / 'best.ckpt_sigma1.0_unmasked_predictions.csv'
        if not f.exists():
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


def _row(section, benchmark, subset, model, val=np.nan, r=np.nan, rmse=np.nan, p=np.nan, B=B_BOOT, is_unlinked=False):
    return {
        'section': section,
        'benchmark': benchmark,
        'subset': subset,
        'model': model,
        'value': val,
        'pearson_r': r,
        'rmse': rmse,
        'p_one_sided': p,
        'B': int(B),
        'is_unlinked': bool(is_unlinked),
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
                rs[g] = float(np.nanmean(p_s))
                rms[g] = float(np.nanmean(e_s))
        return rhos, rs, rms

    m_rho, m_r, m_rm = per_grp_stats(msr_linked)
    u_rho, u_r, u_rm = per_grp_stats(msr_unlinked)
    valid_g = sorted(m_rho.keys())
    n_g = len(valid_g)

    rng = np.random.default_rng(seed)
    g_w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B_BOOT).astype(float) / n_g
    s_w3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
    g_idx = {g: i for i, g in enumerate(valid_g)}

    pt_rho_m = float(np.mean([m_rho[g].mean() for g in valid_g]))
    pt_r_m = float(np.nanmean([m_r[g] for g in valid_g]))
    pt_rm_m = float(np.nanmean([m_rm[g] for g in valid_g]))

    common_u = [g for g in valid_g if g in u_rho]
    if common_u:
        idx_u = [g_idx[g] for g in common_u]
        gw_u = g_w[:, idx_u]
        gw_u = gw_u / np.maximum(gw_u.sum(axis=1, keepdims=True), 1e-12)
        Mm_u = np.vstack([m_rho[g] for g in common_u])
        Mu = np.vstack([u_rho[g] for g in common_u])
        reps_mu = np.einsum('bg,gs,bs->b', gw_u, Mm_u, s_w3) if Mm_u.shape[1] == 3 else (gw_u @ Mm_u.mean(axis=1))
        reps_u = np.einsum('bg,gs,bs->b', gw_u, Mu, s_w3) if Mu.shape[1] == 3 else (gw_u @ Mu.mean(axis=1))
        pt_rho_u = float(np.mean(Mu))
        pt_r_u = float(np.nanmean([u_r[g] for g in common_u]))
        pt_rm_u = float(np.nanmean([u_rm[g] for g in common_u]))
        p_u = one_sided_p(reps_mu - reps_u)
    else:
        pt_rho_u = pt_r_u = pt_rm_u = p_u = np.nan

    out = [
        _row(section, benchmark, subset, 'ESM-MSR', val=pt_rho_m, r=pt_r_m, rmse=pt_rm_m, p=np.nan),
        _row(section, benchmark, subset, 'ESM-MSR (unlinked)', val=pt_rho_u, r=pt_r_u, rmse=pt_rm_u, p=p_u, is_unlinked=True),
    ]

    for cname, carr in comparators:
        c_rho, c_r, c_rm = per_grp_stats(carr)
        common = [g for g in valid_g if g in c_rho]
        if not common:
            continue
        idx_c = [g_idx[g] for g in common]
        gw_c = g_w[:, idx_c]
        gw_c = gw_c / np.maximum(gw_c.sum(axis=1, keepdims=True), 1e-12)
        Mm = np.vstack([m_rho[g] for g in common])
        Mc = np.vstack([c_rho[g] for g in common])
        reps_m = np.einsum('bg,gs,bs->b', gw_c, Mm, s_w3) if Mm.shape[1] == 3 else (gw_c @ Mm.mean(axis=1))
        reps_c = np.einsum('bg,gs,bs->b', gw_c, Mc, s_w3) if Mc.shape[1] == 3 else (gw_c @ Mc.mean(axis=1))
        p_cmp = np.nan if (Mm.shape == Mc.shape and np.allclose(Mm, Mc, atol=1e-12, rtol=0.0)) else one_sided_p(reps_m - reps_c)
        out.append(_row(
            section, benchmark, subset, cname,
            val=float(np.mean(Mc)),
            r=float(np.nanmean([c_r[g] for g in common])),
            rmse=float(np.nanmean([c_rm[g] for g in common])),
            p=p_cmp,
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
    esm3_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM3_SI_MODELS}

    comps_dep = [
        ('ESM-MSR Dual-View (incl. singles)', msr_cb_all_lk),
        ('ESM-MSR (WT-view only)', msr_wt_all_lk),
        ('ESM-MSR σ=0.5', msr05_dep_lk),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['dep'], dg)),
        ('SPURS', deployed_arr(fr, 'spurs', 'spursm')),
        ('MutateEverything', deployed_arr(fr, 'me1', 'me2')),
        ('ThermoMPNN', deployed_arr(fr, 'tmpnn', 'tmpnnd')),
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
        ('ProteinMPNN', fr.preds['pmpnn']),
        ('ProSST', fr.preds['prosst']),
    ]

    for sub, m_sub in [
        ('per_domain_mean_spearman_overall', use),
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
        ('ESM-MSR σ=0.5', apply_link(fr.preds['msrp0@0.5:comb'], dg)),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['comb'], dg)),
        ('SPURS', fr.preds['spursm']),
        ('MutateEverything', fr.preds['me2']),
        ('ThermoMPNN', fr.preds['tmpnnd']),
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
        ('ProteinMPNN', fr.preds['pmpnn']),
    ]
    ctx_capped = load_ctx_preds(fr, 'splits_oct06_capped-test', 'FINAL_p0')
    if ctx_capped is not None:
        comps_epi.insert(1, ('ESM-MSR ctx ctrl', apply_link(ctx_capped, dg)))
    comps_add = [
        ('ESM-MSR σ=0.5', apply_link(fr.preds['msrp0@0.5:wt+'], dg)),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['wt+'], dg)),
        ('SPURS', fr.preds['spurs']),
        ('MutateEverything', fr.preds['me1']),
        ('ThermoMPNN', fr.preds['tmpnn']),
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

    # ---- Full MegaScale split (mega_splits) S2c ----
    fr_m = load_frame('tsuboyama_mega_test')
    sp_m = fr_m.spine
    use_m = sp_m['use'].to_numpy(bool)
    y_m = sp_m['y'].to_numpy(float)
    dg_m = sp_m['dG_wt'].to_numpy(float)
    n_mut_m = sp_m['n_mut'].to_numpy(int)

    m_dep_un = deployed_arr(fr_m, 'msrp0:wt', 'msrp0:comb')
    m_dep_lk = apply_link(m_dep_un, dg_m)
    m_cb_all_lk = apply_link(fr_m.preds['msrp0:comb'], dg_m)
    m_wt_all_lk = apply_link(fr_m.preds['msrp0:wt'], dg_m)
    esm3_mega = {m: load_model_on_frame(fr_m, 'tsuboyama_mega_test', m) for m in ALL_ESM3_SI_MODELS}
    comps_m_dep = [
        ('ESM-MSR Dual-View (incl. singles)', m_cb_all_lk),
        ('ESM-MSR (WT-view only)', m_wt_all_lk),
        (MSR_S0_NAME, apply_link(esm3_mega[MSR_S0_NAME]['dep'], dg_m)),
    ]
    for cname, ks, km in (
        ('SPURS', 'spurs', 'spursm'),
        ('SPURS published', 'spurspub', 'spurspubm'),
        ('MutateEverything', 'me1', 'me2'),
        ('ThermoMPNN', 'tmpnn', 'tmpnnd'),
        ('ThermoMPNN published*', 'tmpnnpub', 'tmpnndpub'),
    ):
        if ks in fr_m.preds and km in fr_m.preds:
            comps_m_dep.append((cname, deployed_arr(fr_m, ks, km)))
    for m_zs in ZERO_SHOT_ESM3_MODELS:
        if esm3_mega[m_zs]:
            comps_m_dep.append((m_zs, esm3_mega[m_zs]['dep']))
    for cname, k in (('Rosetta', 'rosetta'), ('ProteinMPNN', 'pmpnn'), ('ProSST', 'prosst')):
        if k in fr_m.preds:
            comps_m_dep.append((cname, fr_m.preds[k]))
    for sub, m_sub in [
        ('per_domain_mean_spearman_overall', use_m),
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
    comps_m_epi = [(MSR_S0_NAME, apply_link(esm3_mega[MSR_S0_NAME]['comb'], dg_m))] + [
        (cname, fr_m.preds[k])
        for cname, k in (
            ('SPURS', 'spursm'),
            ('SPURS published', 'spurspubm'),
            ('MutateEverything', 'me2'),
            ('ThermoMPNN', 'tmpnnd'),
            ('ThermoMPNN published*', 'tmpnndpub'),
            ('Rosetta', 'rosetta'),
            ('ProteinMPNN', 'pmpnn'),
        )
        if k in fr_m.preds
    ] + [(m_zs, esm3_mega[m_zs]['comb']) for m_zs in ZERO_SHOT_ESM3_MODELS if esm3_mega[m_zs]]
    ctx_mega = load_ctx_preds(fr_m, 'mega_splits-test', 'FINAL_p0_mega')
    if ctx_mega is not None:
        comps_m_epi.insert(0, ('ESM-MSR ctx ctrl', apply_link(ctx_mega, dg_m)))
    comps_m_add = [(MSR_S0_NAME, apply_link(esm3_mega[MSR_S0_NAME]['wt+'], dg_m))] + [
        (cname, fr_m.preds[k])
        for cname, k in (
            ('SPURS', 'spurs'),
            ('SPURS published', 'spurspub'),
            ('MutateEverything', 'me1'),
            ('ThermoMPNN', 'tmpnn'),
            ('ThermoMPNN published*', 'tmpnnpub'),
            ('Rosetta', 'rosetta+'),
            ('ProteinMPNN', 'pmpnn+'),
            ('ProSST', 'prosst'),
        )
        if k in fr_m.preds
    ] + [(m_zs, esm3_mega[m_zs]['wt+']) for m_zs in ZERO_SHOT_ESM3_MODELS if esm3_mega[m_zs]]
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
def compute_s3_epistasis() -> list[dict]:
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

    wt05_lk = apply_link(np.atleast_2d(fr.preds['msrp0@0.5:wt'])[:, idx], dg)
    cb05_lk = apply_link(np.atleast_2d(fr.preds['msrp0@0.5:comb'])[:, idx], dg)
    ctx_full = load_ctx_preds(fr, 'splits_oct06_capped-test', 'FINAL_p0')
    esm3_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM3_SI_MODELS}

    model_defs = [
        ('ESM-MSR', wt_lk, cb_lk),
        ('ESM-MSR (unlinked)', wt_un, cb_un),
        ('ESM-MSR σ=0.5', wt05_lk, cb05_lk),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['wt'][:, idx], dg), apply_link(esm3_cap[MSR_S0_NAME]['comb'][:, idx], dg)),
    ]
    if ctx_full is not None:
        ctx_cb_lk = apply_link(ctx_full[:, idx], dg)
        model_defs.append(('ESM-MSR ctx ctrl', wt_lk, ctx_cb_lk))
    model_defs.extend([
        ('SPURS-multi', np.atleast_2d(fr.preds['spurs'])[:, idx], np.atleast_2d(fr.preds['spursm'])[:, idx]),
        ('MutateEverything Stage 2', np.atleast_2d(fr.preds['me1'])[:, idx], np.atleast_2d(fr.preds['me2'])[:, idx]),
        ('ThermoMPNN-D', np.atleast_2d(fr.preds['tmpnn'])[:, idx], np.atleast_2d(fr.preds['tmpnnd'])[:, idx]),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg+'])[:, idx], np.atleast_2d(fr.preds['geoddg'])[:, idx]),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta+'])[:, idx], np.atleast_2d(fr.preds['rosetta'])[:, idx]),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['wt'][:, idx], esm3_cap[ESM3_SO_NAME]['comb'][:, idx]),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['wt'][:, idx], esm3_cap[ESM3_S_NAME]['comb'][:, idx]),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['wt'][:, idx], esm3_cap[ESM3_M_NAME]['comb'][:, idx]),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['wt'][:, idx], esm3_cap[ESM3_L_NAME]['comb'][:, idx]),
        ('ProteinMPNN', np.atleast_2d(fr.preds['pmpnn+'])[:, idx], np.atleast_2d(fr.preds['pmpnn'])[:, idx]),
    ])

    # Point metrics + tables for all models in model_defs
    rows: list[dict] = []
    dpred_by_model: dict[str, np.ndarray] = {}
    sat_pred_by_model: dict[str, np.ndarray] = {}
    tbls_by_model: dict[str, list] = {}
    sat_true_ref: np.ndarray | None = None
    tbl_ref = None

    emit_full_set = {
        'ESM-MSR', 'ESM-MSR (unlinked)', 'ESM-MSR σ=0.5', 'ESM-MSR ctx ctrl',
        MSR_S0_NAME, ESM3_SO_NAME, ESM3_S_NAME, ESM3_M_NAME, ESM3_L_NAME,
    }
    s3a_metric_map = [
        ('naive', 'naive_rho', 'naive_rho (all_doubles)'),
        ('beyond', 'beyond_rho', 'beyond_rho (all_doubles)'),
        ('pair', 'pair_rho', 'pair_rho (all_doubles)'),
        ('line', 'line_rho', 'line_rho (all_doubles)'),
        ('cmag_all', 'cell_mag_pooled', 'cell_mag_pooled (all_doubles)'),
        ('cmag_gt0', 'cell_mag_gt0', 'cell_mag_gt0 (dG_add_gt0)'),
    ]

    for mname, W, C in model_defs:
        n_s = min(W.shape[0], C.shape[0])
        dps = []
        sat_ps = []
        tbl_list = []
        acc = {k: [] for k in ('naive', 'beyond', 'pair', 'line', 'cmag_all', 'cmag_gt0', 'r_all', 'rm_all', 'r_gt0', 'rm_gt0', 'mcc_raw', 'mcc_sat')}
        for s in range(n_s):
            items = dict(base_items, wt=W[s], mt=C[s], comb=C[s])
            tbl = E.Table(items, None, heads=('comb', 'add'))
            tbl_list.append(tbl)
            if tbl_ref is None:
                tbl_ref = tbl
            res = EPI_LIB.compute_epi_metrics(tbl, head='comb', extended=True)
            dp = tbl.P['comb'] - (tbl.PA['add'] + tbl.PB['add'])
            dps.append(dp)
            dt = tbl.dddG
            gt0 = tbl.x > 0
            ym_s, yp_s = E.beyond_global(tbl, 'comb')
            if sat_true_ref is None:
                sat_true_ref = ym_s
            sat_ps.append(yp_s)
            acc['naive'].append(res['naive_rho'])
            acc['beyond'].append(res['beyond_rho'])
            acc['pair'].append(res['pair_rho'])
            acc['line'].append(res['line_rho'])
            acc['cmag_all'].append(res['cell_mag_pooled'])
            acc['cmag_gt0'].append(res['cell_mag_gt0'])
            acc['r_all'].append(safe_pearson(dp, dt))
            acc['rm_all'].append(safe_rmse(dp, dt))
            acc['r_gt0'].append(safe_pearson(dp[gt0], dt[gt0]))
            acc['rm_gt0'].append(safe_rmse(dp[gt0], dt[gt0]))
            acc['mcc_raw'].append(safe_mcc(dp > 0, dt > 0))
            ok_s = np.isfinite(ym_s) & np.isfinite(yp_s)
            acc['mcc_sat'].append(safe_mcc(yp_s[ok_s] > 0, ym_s[ok_s] > 0))
        dpred_by_model[mname] = np.vstack(dps)
        sat_pred_by_model[mname] = np.vstack(sat_ps)
        tbls_by_model[mname] = tbl_list

        if mname in emit_full_set:
            is_un = (mname == 'ESM-MSR (unlinked)')
            for mk, _, sub_lbl in s3a_metric_map:
                rows.append(_row(
                    'epistasis_s3a', 'MegaScale_epistasis_5level_hierarchy', sub_lbl, mname,
                    val=float(np.mean(acc[mk])), r=float(np.mean(acc['r_all'])), rmse=float(np.mean(acc['rm_all'])),
                    B=B_EPI_HIER, is_unlinked=is_un,
                ))
            rows.append(_row('epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'all_doubles', mname,
                             val=float(np.mean(acc['rm_all'])), r=float(np.mean(acc['r_all'])), rmse=float(np.mean(acc['rm_all'])), is_unlinked=is_un))
            rows.append(_row('epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', 'dG_add_gt0', mname,
                             val=float(np.mean(acc['rm_gt0'])), r=float(np.mean(acc['r_gt0'])), rmse=float(np.mean(acc['rm_gt0'])), is_unlinked=is_un))
            rows.append(_row('epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_raw_dddG_gt0', mname,
                             val=float(np.mean(acc['mcc_raw'])), is_unlinked=is_un))
            rows.append(_row('epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', 'epistasis_sign_MCC_saturation_corrected_r_gt0', mname,
                             val=float(np.mean(acc['mcc_sat'])), is_unlinked=is_un))

    # Paired domain-cluster x seed bootstrap for S3a (all 6 hierarchy metrics!)
    dt_all = tbl_ref.dddG
    gt0_mask = tbl_ref.x > 0
    dg_id = np.asarray(tbl_ref.lib, dtype=int)
    n_dg = int(dg_id.max()) + 1

    # Domain-cloning paired bootstrap for S3a using EPI_LIB.boot_epistasis_models
    tbl_by_ms = {(mname, s_i): t for mname, _, _ in model_defs for s_i, t in enumerate(tbls_by_model[mname])}
    boot_m_specs = [(mname, mname, 'comb') for mname, _, _ in model_defs]
    _, s3a_reps_arr, s3a_mnames = EPI_LIB.boot_epistasis_models(
        tbl_by_ms, boot_m_specs, B=B_EPI_HIER, seed=77, jobs=8, extended=True,
    )
    m_to_idx = {mname: i for i, (mname, _, _) in enumerate(model_defs)}
    k_to_idx = {k: i for i, k in enumerate(s3a_mnames)}
    msr_i = m_to_idx['ESM-MSR']
    for mname, _, _ in model_defs:
        if mname == 'ESM-MSR':
            continue
        ci = m_to_idx[mname]
        for _, ek, sub_lbl in s3a_metric_map:
            ki = k_to_idx[ek]
            p_s3a = one_sided_p(s3a_reps_arr[:, msr_i, ki] - s3a_reps_arr[:, ci, ki])
            if mname in emit_full_set:
                for rr in rows:
                    if rr['section'] == 'epistasis_s3a' and rr['subset'] == sub_lbl and rr['model'] == mname:
                        rr['p_one_sided'] = p_s3a
                        rr['B'] = B_EPI_HIER
            else:
                rows.append(_row('epistasis_s3a', 'MegaScale_epistasis_5level_hierarchy', sub_lbl, mname, p=p_s3a, B=B_EPI_HIER))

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
            if mname in emit_full_set:
                for rr in rows:
                    if rr['section'] == 'epistasis_s3b_rmse' and rr['subset'] == sub_k and rr['model'] == mname:
                        rr['p_one_sided'] = p_v
            else:
                rows.append(_row('epistasis_s3b_rmse', 'MegaScale_capped_test_epistasis_RMSE', sub_k, mname, p=p_v))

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
            if mname in emit_full_set:
                for rr in rows:
                    if rr['section'] == 'epistasis_s3b_mcc' and rr['subset'] == sub_lbl and rr['model'] == mname:
                        rr['p_one_sided'] = p_m
            else:
                rows.append(_row('epistasis_s3b_mcc', 'MegaScale_capped_test_epistasis', sub_lbl, mname, p=p_m))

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
    esm3_cap = {m: load_model_on_frame(fr, 'tsuboyama_capped_test', m) for m in ALL_ESM3_SI_MODELS}

    comps = [
        ('ESM-MSR Dual-View (incl. singles)', msr_cb_lk),
        ('ESM-MSR (WT-view only)', msr_wt_lk),
        (MSR_S0_NAME, apply_link(esm3_cap[MSR_S0_NAME]['dep'][:, ok], dg)),
        ('SPURS', deployed_arr(fr, 'spurs', 'spursm')[:, ok]),
        ('MutateEverything', deployed_arr(fr, 'me1', 'me2')[:, ok]),
        ('ThermoMPNN', deployed_arr(fr, 'tmpnn', 'tmpnnd')[:, ok]),
        ('GeoDDG-3D', np.atleast_2d(fr.preds['geoddg'])[:, ok]),
        ('Rosetta', np.atleast_2d(fr.preds['rosetta'])[:, ok]),
        (ESM3_SO_NAME, esm3_cap[ESM3_SO_NAME]['dep'][:, ok]),
        (ESM3_S_NAME, esm3_cap[ESM3_S_NAME]['dep'][:, ok]),
        (ESM3_M_NAME, esm3_cap[ESM3_M_NAME]['dep'][:, ok]),
        (ESM3_L_NAME, esm3_cap[ESM3_L_NAME]['dep'][:, ok]),
    ]

    rng = np.random.default_rng(101)
    gw = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=B_BOOT).astype(float)
    sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
    cnt_g = np.bincount(gid, minlength=n_g).astype(float)
    tot_n = gw @ cnt_g

    def boot_pooled_rmse(P: np.ndarray):
        n_s = P.shape[0]
        pt = float(np.mean([np.sqrt(np.mean((P[s] - y) ** 2)) for s in range(n_s)]))
        sse_gs = np.zeros((n_g, n_s), dtype=float)
        for s in range(n_s):
            np.add.at(sse_gs[:, s], gid, (P[s] - y) ** 2)
        rmse_bs = np.sqrt((gw @ sse_gs) / np.maximum(tot_n[:, None], 1.0))
        reps = np.sum(rmse_bs * sw3, axis=1) if n_s == 3 else rmse_bs[:, 0]
        return pt, reps

    pt_lk, rep_lk = boot_pooled_rmse(msr_lk)
    pt_un, rep_un = boot_pooled_rmse(msr_un)

    rows = [
        _row('thermo_rmse_s4c', 'tsuboyama_capped_test', 'rmse_raw', 'ESM-MSR', val=pt_lk, rmse=pt_lk),
        _row('thermo_rmse_s4c', 'tsuboyama_capped_test', 'rmse_raw', 'ESM-MSR (unlinked)', val=pt_un, rmse=pt_un, p=one_sided_p(rep_un - rep_lk), is_unlinked=True),
    ]
    for cname, carr in comps:
        pt_c, rep_c = boot_pooled_rmse(carr)
        rows.append(_row('thermo_rmse_s4c', 'tsuboyama_capped_test', 'rmse_raw', cname, val=pt_c, rmse=pt_c, p=one_sided_p(rep_c - rep_lk)))
    return rows


def compute_s4_ctx_ptmul() -> list[dict]:
    print('[3b/6] Computing context-control stats for S4 (PTMUL & PTMUL-D) and S4c (PTMUL RMSE)...')
    rows: list[dict] = []
    for bm_lbl, ds_key, folder in (('PTMUL', 'ptmul', 'PTMUL'), ('PTMUL-D', 'ptmuld', 'ptmuld')):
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
        rho_c = float(np.mean([safe_spearman(ctx_ok[s], y) for s in range(n_s)]))
        r_c = float(np.mean([safe_pearson(ctx_ok[s], y) for s in range(n_s)]))
        rm_c = float(np.mean([safe_rmse(ctx_ok[s], y) for s in range(n_s)]))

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
            val=rho_c, r=r_c, rmse=rm_c, p=p_mut, B=B_p,
        ))
        if ds_key == 'ptmul':
            rows.append(_row(
                'thermo_rmse_s4c', 'ptmul', 'rmse_raw', 'ESM-MSR ctx ctrl',
                val=rm_c, r=r_c, rmse=rm_c, p=p_rmse, B=B_p,
            ))
    return rows


def compute_s5a_unlinked_mgnify_rocklin() -> list[dict]:
    print('[4/6] Computing per-WT ESM-MSR (sigma=0) and ESM3 family stats & p-values for S5a (MGnify & Rocklin)...')
    from msr_analysis.stats import boot_domain_seeds
    from pipelines import p04_mgnify_rocklin as p04
    rows: list[dict] = []
    for run, src, bm, seed in (
        ('all', 'mgnify', 'MGnify_heldout_per_wt', 81),
        ('rdenovo', 'rocklin_denovo', 'Rocklin_designs_heldout_per_wt', 82),
    ):
        excl = set(heldout_excluded(src))
        pkl_p = WT_SI / 'analysis/cache' / f'frame_mgnify_FINAL_p0_{run}_s123.pkl'
        if not pkl_p.exists():
            pkl_p = ROOT / 'repo/analysis/cache' / f'frame_mgnify_FINAL_p0_{run}_s123.pkl'
        with open(pkl_p, 'rb') as fh:
            fr = pickle.load(fh)
        sp = fr.spine
        m = sp['use'].to_numpy() & (~sp['code_wt'].astype(str).isin(excl).to_numpy())
        y = sp.loc[m, 'y'].to_numpy(float)
        uids = sp.loc[m, 'id'].astype(str)
        code, uniq = pd.factorize(sp.loc[m, 'code_wt'].astype(str))
        code = code.astype(np.int64)
        n_uniq = len(uniq)
        cnt = np.bincount(code, minlength=n_uniq)
        big = cnt >= p04.MIN_VARIANTS
        n_big = int(big.sum())
        big_mask = np.isin(code, np.flatnonzero(big))

        P_un = np.atleast_2d(fr.preds['comb'])[:, m]
        model_preds: dict[str, np.ndarray] = {'ESM-MSR': P_un}
        for mname in ALL_ESM3_SI_MODELS:
            arr = load_mgnify_rocklin_pred(mname, src, uids)
            if arr is None or not np.isfinite(arr).all():
                continue
            model_preds[mname] = arr[None, :]

        scaf_counts = np.random.default_rng(3).multinomial(n_big, np.full(n_big, 1.0 / n_big), size=B_BOOT).astype(float)
        seed_w = np.random.default_rng(17).multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
        pt_wt, rep_wt = {}, {}
        for mn, P in model_preds.items():
            V = np.column_stack([p04._scaffold_rho_per_seed(code, n_uniq, P[s], y)[big] for s in range(P.shape[0])])
            ok = np.isfinite(V).all(axis=1)
            if not ok.any():
                continue
            V_use = np.where(ok[:, None], V, np.nan)
            _, reps_s = boot_domain_seeds(V_use, B=B_BOOT, counts=scaf_counts, seed_weights={3: seed_w} if V.shape[1] > 1 else None)
            pt_wt[mn] = float(np.nanmean(np.nanmean(V_use, axis=0)))
            rep_wt[mn] = reps_s
        if 'ESM-MSR' not in rep_wt:
            continue
        msr_reps = rep_wt['ESM-MSR']
        for mn, P in model_preds.items():
            if mn == 'ESM-MSR' or mn not in pt_wt:
                continue
            r_v = float(np.mean([safe_pearson(P[s, big_mask], y[big_mask]) for s in range(P.shape[0])]))
            rm_v = float(np.mean([safe_rmse(P[s, big_mask], y[big_mask]) for s in range(P.shape[0])]))
            p_v = one_sided_p(msr_reps - rep_wt[mn])
            rows.append(_row(
                'ood_s5a_per_wt', bm, 'per_wt_mean_spearman_rho', mn,
                val=pt_wt[mn], r=r_v, rmse=rm_v, p=p_v, B=B_BOOT,
                is_unlinked=False,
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
    wt_un = np.atleast_2d(fr.preds['msrp0:wt'])[:, m]
    wt_lk = apply_link(wt_un, dg)
    r_lk = float(np.mean([safe_pearson(wt_lk[s], y) for s in range(wt_lk.shape[0])]))
    rm_lk = float(np.mean([safe_rmse(wt_lk[s], y) for s in range(wt_lk.shape[0])]))
    r_un = float(np.mean([safe_pearson(wt_un[s], y) for s in range(wt_un.shape[0])]))
    rm_un = float(np.mean([safe_rmse(wt_un[s], y) for s in range(wt_un.shape[0])]))
    cb_un = np.atleast_2d(fr.preds['msrp0:comb'])[:, m]
    cb_lk = apply_link(cb_un, dg)
    r_cb_lk = float(np.mean([safe_pearson(cb_lk[s], y) for s in range(cb_lk.shape[0])]))
    rm_cb_lk = float(np.mean([safe_rmse(cb_lk[s], y) for s in range(cb_lk.shape[0])]))

    out = [
        _row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR', r=r_lk, rmse=rm_lk),
        _row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR (unlinked)', r=r_un, rmse=rm_un, is_unlinked=True),
        _row('screening_s6b', 'Figure4b_MegaScale_singles_nocys', 'pool', 'ESM-MSR Dual-View (incl. singles)', r=r_cb_lk, rmse=rm_cb_lk),
    ]
    # Also compute full hit/recovery rates + paired p-values for ESM-MSR (unlinked) on MegaScale Singles no-Cys
    for K in (1, 10, 50):
        tabs_lk = [scr_core.per_protein_table(g_ok, wt_lk[s], y, K, 0.5).set_index('group') for s in range(wt_lk.shape[0])]
        tabs_un = [scr_core.per_protein_table(g_ok, wt_un[s], y, K, 0.5).set_index('group') for s in range(wt_un.shape[0])]
        g_comm = sorted(set.intersection(*(set(t.index) for t in tabs_lk + tabs_un)))
        n_d = len(g_comm)
        rng = np.random.default_rng(7900 + K)
        gw = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=B_BOOT).astype(float) / n_d
        sw3 = rng.multinomial(3, np.full(3, 1.0 / 3.0), size=B_BOOT).astype(float) / 3.0
        for col_k, met_lbl in (('hit', 'hit_rate_gt_0.5'), ('rec', 'P_at_least_one_hit')):
            if col_k == 'rec' and K == 1:
                continue
            am = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_lk])
            au = np.column_stack([t.reindex(g_comm)[col_k].to_numpy(float) for t in tabs_un])
            rm = np.einsum('bd,ds,bs->b', gw, am, sw3)
            ru = np.einsum('bd,ds,bs->b', gw, au, sw3)
            out.append(_row(
                'screening_s6b_rates', 'Figure4b_MegaScale_singles_nocys', f'{met_lbl}@K={K}',
                'ESM-MSR (unlinked)', val=float(np.mean(au)), r=r_un, rmse=rm_un, p=one_sided_p(rm - ru), is_unlinked=True,
            ))
    return out


def main() -> None:
    global B_BOOT, B_EPI_HIER
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000, help='Bootstrap replicates (use 10000 for final publication)')
    args = ap.parse_args()
    B_BOOT = int(args.B)
    B_EPI_HIER = int(args.B)
    rows: list[dict] = []
    rows.extend(compute_s2_megascale())
    rows.extend(compute_s3_epistasis())
    rows.extend(compute_s4c_megascale_rmse())
    rows.extend(compute_s4_ctx_ptmul())
    rows.extend(compute_s5a_unlinked_mgnify_rocklin())
    rows.extend(compute_s6b_megascale_singles())
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f'\nSaved {len(df)} Tobit-linked override/unlinked/ctx rows to {OUT_CSV}')
    print(df.groupby(['section', 'benchmark'])['model'].count().to_string())


if __name__ == '__main__':
    main()
