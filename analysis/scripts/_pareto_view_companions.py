"""Compute & cache WT-view (additive) vs. Combined (Dual-view) coordinates for ProSST & ESM-MSR
across all supplementary Pareto frontier figures, plus shared hollow/solid marker rendering helpers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from msr_analysis.data import load_frame
from msr_analysis.paths import MSR_ROOT, PUBLIC, RETRAINED, atomic_to_csv, resolve_family_dir, results_dir
from msr_analysis.proteingym import _comb_csv_path, _wt_csv_path, pgym_reference

from _si_esm3_loaders import MSR_S0_NAME, load_model_on_frame
from pairwise_ensemble_heatmap import EXT12_DDG, MIN_N, SEEDS, _safe_rho

CACHE_SCHEMA_VERSION = 2


def _cache_csv_path() -> Path:
    return results_dir('99_misc/pareto_thermo_nonstab', create=True) / 'wt_vs_combined_companions.csv'


def _map_col(fp: Path | None, kcol: str, vcol: str, target_s: pd.Series) -> np.ndarray:
    if fp is None or not fp.exists():
        return np.full(len(target_s), np.nan, dtype=np.float64)
    d = pd.read_csv(fp, usecols=[kcol, vcol]).drop_duplicates(kcol)
    return target_s.map(d.set_index(kcol)[vcol]).to_numpy(dtype=np.float64)


def load_wt_vs_combined_companions(*, refresh: bool = False) -> pd.DataFrame:
    """Return tidy DataFrame indexed by `(model, view)` (`view` in `{'wt', 'combined'}`).

    Models covered:
      - `'ProSST'` (`ProSST-2048`: published WT-view vs. `prosst_multi/dual_unmasked` Dual-view)
      - `'ESM-MSR σ=0'`
      - `'ESM-MSR σ=0.5'`
      - `'ESM-MSR'` (`σ = 1.0`)
    """
    cache_p = _cache_csv_path()
    if cache_p.exists() and not refresh:
        df = pd.read_csv(cache_p)
        if 'schema_version' in df.columns and int(df['schema_version'].iloc[0]) == CACHE_SCHEMA_VERSION:
            return df.set_index(['model', 'view'])

    # 1. External Thermostability (8 clean sets pooled & deduplicated; n = 9,410)
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}

    def _eval_ext12_ddg(get_fn) -> float:
        parts = []
        for ds in EXT12_DDG:
            fr = frames[ds]
            sp = fr.spine
            use = sp['use'].to_numpy() & np.isfinite(sp['y'].to_numpy(dtype=np.float64))
            arr = get_fn(fr, ds)[:, use]
            part = pd.DataFrame({
                'id': sp['id'].astype(str).to_numpy()[use],
                'y': sp['y'].to_numpy(dtype=np.float64)[use],
            })
            for s_i in range(arr.shape[0]):
                part[f's{s_i}'] = arr[s_i]
            parts.append(part)
        cat = pd.concat(parts, ignore_index=True)
        scols = [c for c in cat.columns if c.startswith('s')]
        ded = cat.groupby('id', sort=False)[['y'] + scols].mean().reset_index()
        y_v = ded['y'].to_numpy(dtype=np.float64)
        return float(np.mean([_safe_rho(ded[c].to_numpy(dtype=np.float64), y_v, min_n=5) for c in scols]))

    # Note: On EXT12_DDG, ProSST single-mutant CSVs use unmasked WT log-odds (~ -5.0 mean), whereas
    # `prosst:comb` on PTMUL cancels single-site self-bias (~ -1.4 mean). We record both the
    # Main-Fig-3d/SI deployed convention (`thermo`: WT-view across EXT12_DDG for ProSST) and raw PTMUL
    # `prosst:comb` (`thermo_raw_ptmul_comb`).
    prosst_th_wt = _eval_ext12_ddg(lambda fr, ds: fr.preds['prosst'])
    prosst_th_raw_comb = _eval_ext12_ddg(lambda fr, ds: fr.preds['prosst:comb'] if ds in ('ptmul', 'm1261') else fr.preds['prosst'])

    s0_th_wt = _eval_ext12_ddg(lambda fr, ds: load_model_on_frame(fr, ds, MSR_S0_NAME)['wt'])
    s0_th_cb = _eval_ext12_ddg(lambda fr, ds: load_model_on_frame(fr, ds, MSR_S0_NAME)['dep' if ds in ('ptmul', 'm1261') else 'wt'])

    s05_th_wt = _eval_ext12_ddg(lambda fr, ds: fr.preds['msrp0@0.5:wt'])
    s05_th_cb = _eval_ext12_ddg(lambda fr, ds: fr.preds['msrp0@0.5:comb'] if ds in ('ptmul', 'm1261') else fr.preds['msrp0@0.5:wt'])

    s10_th_wt = _eval_ext12_ddg(lambda fr, ds: fr.preds['msrp0:wt'])
    s10_th_cb = _eval_ext12_ddg(lambda fr, ds: fr.preds['msrp0:comb'] if ds in ('ptmul', 'm1261') else fr.preds['msrp0:wt'])

    e6b05_th_wt = _eval_ext12_ddg(lambda fr, ds: load_model_on_frame(fr, ds, 'ESMC-6B-MSR σ=0.5')['wt'])
    e6b05_th_cb = _eval_ext12_ddg(lambda fr, ds: load_model_on_frame(fr, ds, 'ESMC-6B-MSR σ=0.5')['dep' if ds in ('ptmul', 'm1261') else 'wt'])
    e6b10_th_wt = _eval_ext12_ddg(lambda fr, ds: load_model_on_frame(fr, ds, 'ESMC-6B-MSR')['wt'])
    e6b10_th_cb = _eval_ext12_ddg(lambda fr, ds: load_model_on_frame(fr, ds, 'ESMC-6B-MSR')['dep' if ds in ('ptmul', 'm1261') else 'wt'])

    # 2. Held-out Domainome (436 single-mutant domains -> WT-view == deployed Combined)
    fr_dom = load_frame('domainome', heldout=True)
    sp_d = fr_dom.spine
    use_d = sp_d['use'].to_numpy() & np.isfinite(sp_d['y'].to_numpy(dtype=np.float64))
    y_d = sp_d['y'].to_numpy(dtype=np.float64)[use_d]
    grps_d = sp_d['group'].astype(str).to_numpy()[use_d]
    df_idx = pd.DataFrame({'g': grps_d, 'i': np.arange(len(grps_d))})
    grp_slices = [sub['i'].to_numpy() for _, sub in df_idx.groupby('g', sort=False) if len(sub) >= MIN_N]

    def _eval_dom(pred_arr: np.ndarray) -> float:
        A = pred_arr[:, use_d]
        vals = []
        for s_i in range(A.shape[0]):
            vals.append(float(np.nanmean([_safe_rho(A[s_i, sl], y_d[sl], min_n=MIN_N) for sl in grp_slices])))
        return float(np.mean(vals))

    dom_prosst = _eval_dom(fr_dom.preds['prosst'])
    dom_s0 = _eval_dom(fr_dom.preds['msrrel@0:wt'])
    dom_s05 = _eval_dom(fr_dom.preds['msrp0@0.5:wt'])
    dom_s10 = _eval_dom(fr_dom.preds['msrp0:wt'])
    dom_e6b05 = _eval_dom(load_model_on_frame(fr_dom, 'domainome', 'ESMC-6B-MSR σ=0.5')['wt'])
    dom_e6b10 = _eval_dom(load_model_on_frame(fr_dom, 'domainome', 'ESMC-6B-MSR')['wt'])

    # 3. ProteinGym (176 unseen assays; compute both seed-mean-pred rho and mean-of-seed-rhos)
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    dms_ids = list(ref176.index)
    cats = ref176['category'].astype(str)
    unips = ref176['uniprot'].astype(str)
    n_dms = len(dms_ids)

    keys = [
        ('ProSST', 'wt', 'sm'), ('ProSST', 'combined', 'sm'),
        ('ProSST', 'wt', 'rm'), ('ProSST', 'combined', 'rm'),
        ('ESM-MSR σ=0', 'wt', 'sm'), ('ESM-MSR σ=0', 'combined', 'sm'),
        ('ESM-MSR σ=0', 'wt', 'rm'), ('ESM-MSR σ=0', 'combined', 'rm'),
        ('ESM-MSR σ=0.5', 'wt', 'sm'), ('ESM-MSR σ=0.5', 'combined', 'sm'),
        ('ESM-MSR σ=0.5', 'wt', 'rm'), ('ESM-MSR σ=0.5', 'combined', 'rm'),
        ('ESM-MSR', 'wt', 'sm'), ('ESM-MSR', 'combined', 'sm'),
        ('ESM-MSR', 'wt', 'rm'), ('ESM-MSR', 'combined', 'rm'),
        ('ESMC-6B-MSR σ=0.5', 'wt', 'sm'), ('ESMC-6B-MSR σ=0.5', 'combined', 'sm'),
        ('ESMC-6B-MSR σ=0.5', 'wt', 'rm'), ('ESMC-6B-MSR σ=0.5', 'combined', 'rm'),
        ('ESMC-6B-MSR', 'wt', 'sm'), ('ESMC-6B-MSR', 'combined', 'sm'),
        ('ESMC-6B-MSR', 'wt', 'rm'), ('ESMC-6B-MSR', 'combined', 'rm'),
    ]
    pa = {k: np.full(n_dms, np.nan, dtype=np.float64) for k in keys}

    for idx, dms in enumerate(dms_ids):
        tmp_fp = RETRAINED / 'thermompnn/predictions/single_additive/seed1/proteingym' / f'{dms}.csv'
        dt = pd.read_csv(tmp_fp, usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'DMS_score'])
        y = dt['DMS_score'].to_numpy(dtype=np.float64)
        mut_s = dt['mutant'].astype(str)
        ren_s = dt['mut_type_renumbered'].astype(str)
        has_mm = bool((dt['n_mut'] > 1).any())

        zs_fp = MSR_ROOT / 'zero_shot' / f'{dms}.csv'
        v_pw = _map_col(zs_fp, 'mutant', 'ProSST-2048', mut_s)
        pm_unm = PUBLIC / 'prosst_multi/dual_unmasked/proteingym_multi' / f'{dms}.csv.gz'
        v_pc = _map_col(pm_unm, 'mutant', 'comb_pred', mut_s) if (has_mm and pm_unm.exists()) else v_pw
        r_pw = _safe_rho(v_pw, y, min_n=3)
        r_pc = _safe_rho(v_pc, y, min_n=3)
        pa[('ProSST', 'wt', 'sm')][idx] = pa[('ProSST', 'wt', 'rm')][idx] = r_pw
        pa[('ProSST', 'combined', 'sm')][idx] = pa[('ProSST', 'combined', 'rm')][idx] = r_pc

        p_wt0 = resolve_family_dir(MSR_ROOT / 'final_pgym_wt_sigma0_no_plddt', 'FINAL_p0') / 's1' / f'{dms}.csv'
        p_cb0 = MSR_ROOT / 'pgym_results/unmasked-esm-msr-small/sigma0.0_no_plddt' / f'{dms}.csv'
        vw0 = _map_col(p_wt0, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
        vc0 = _map_col(p_cb0, 'mut_type_renumbered', 'combined_pred', ren_s) if (has_mm and p_cb0.exists()) else vw0
        r_w0 = _safe_rho(vw0, y, min_n=3)
        r_c0 = _safe_rho(vc0, y, min_n=3)
        pa[('ESM-MSR σ=0', 'wt', 'sm')][idx] = pa[('ESM-MSR σ=0', 'wt', 'rm')][idx] = r_w0
        pa[('ESM-MSR σ=0', 'combined', 'sm')][idx] = pa[('ESM-MSR σ=0', 'combined', 'rm')][idx] = r_c0

        for sig, m_key in ((0.5, 'ESM-MSR σ=0.5'), (1.0, 'ESM-MSR')):
            wt_seeds, cb_seeds = [], []
            for k in SEEDS:
                fw = _wt_csv_path('FINAL_p0', k, dms, sig, include_fallback_small=True)
                vw = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
                wt_seeds.append(vw)
                fc = _comb_csv_path('FINAL_p0', k, dms, sig) if has_mm else None
                vc = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s) if (fc is not None and fc.exists()) else vw
                cb_seeds.append(vc)
            wt_mat = np.vstack(wt_seeds)
            cb_mat = np.vstack(cb_seeds)
            pa[(m_key, 'wt', 'sm')][idx] = _safe_rho(np.nanmean(wt_mat, axis=0), y, min_n=3)
            pa[(m_key, 'combined', 'sm')][idx] = _safe_rho(np.nanmean(cb_mat, axis=0), y, min_n=3)
            pa[(m_key, 'wt', 'rm')][idx] = float(np.nanmean([_safe_rho(wt_mat[s], y, min_n=3) for s in range(3)]))
            pa[(m_key, 'combined', 'rm')][idx] = float(np.nanmean([_safe_rho(cb_mat[s], y, min_n=3) for s in range(3)]))

        for sig, m_key in ((0.5, 'ESMC-6B-MSR σ=0.5'), (1.0, 'ESMC-6B-MSR')):
            wt_root = resolve_family_dir(MSR_ROOT / ('final_pgym_wt' if sig == 1.0 else 'final_pgym_wt_sigma0.5'), 'FINAL_p0_esmc6b')
            cb_root = resolve_family_dir(MSR_ROOT / ('final_pgym_comb' if sig == 1.0 else 'final_pgym_comb_sigma0.5'), 'FINAL_p0_esmc6b')
            wt_seeds, cb_seeds = [], []
            for k in SEEDS:
                fw = wt_root / f's{k}' / f'{dms}.csv'
                vw = _map_col(fw, 'mut_type_renumbered', 'wt_lora_pred', ren_s)
                wt_seeds.append(vw)
                fc = (cb_root / f's{k}' / f'{dms}.csv') if has_mm else None
                vc = _map_col(fc, 'mut_type_renumbered', 'combined_pred', ren_s) if (fc is not None and fc.exists()) else vw
                cb_seeds.append(vc)
            wt_mat = np.vstack(wt_seeds)
            cb_mat = np.vstack(cb_seeds)
            pa[(m_key, 'wt', 'sm')][idx] = _safe_rho(np.nanmean(wt_mat, axis=0), y, min_n=3)
            pa[(m_key, 'combined', 'sm')][idx] = _safe_rho(np.nanmean(cb_mat, axis=0), y, min_n=3)
            pa[(m_key, 'wt', 'rm')][idx] = float(np.nanmean([_safe_rho(wt_mat[s], y, min_n=3) for s in range(3)]))
            pa[(m_key, 'combined', 'rm')][idx] = float(np.nanmean([_safe_rho(cb_mat[s], y, min_n=3) for s in range(3)]))

    def _agg_pg(arr: np.ndarray) -> dict[str, float]:
        c_means = {}
        for c_nm in ('Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness'):
            mask = np.flatnonzero((cats == c_nm).to_numpy())
            u_df = pd.DataFrame({'u': unips.iloc[mask].to_numpy(), 'idx': mask})
            u_vals = [float(np.nanmean(arr[sub['idx'].to_numpy()])) for _, sub in u_df.groupby('u', sort=False)]
            c_means[c_nm] = float(np.nanmean(u_vals))
        return dict(
            nonstab4=float(np.mean([c_means[c] for c in ('Expression', 'Activity', 'Binding', 'OrganismalFitness')])),
            biophys2=float(np.mean([c_means['Stability'], c_means['Expression']])),
            func3=float(np.mean([c_means['Activity'], c_means['Binding'], c_means['OrganismalFitness']])),
            pg5=float(np.mean(list(c_means.values()))),
        )

    th_dom = {
        ('ProSST', 'wt'): (prosst_th_wt, prosst_th_wt, dom_prosst),
        ('ProSST', 'combined'): (prosst_th_wt, prosst_th_raw_comb, dom_prosst),
        ('ESM-MSR σ=0', 'wt'): (s0_th_wt, s0_th_wt, dom_s0),
        ('ESM-MSR σ=0', 'combined'): (s0_th_cb, s0_th_cb, dom_s0),
        ('ESM-MSR σ=0.5', 'wt'): (s05_th_wt, s05_th_wt, dom_s05),
        ('ESM-MSR σ=0.5', 'combined'): (s05_th_cb, s05_th_cb, dom_s05),
        ('ESM-MSR', 'wt'): (s10_th_wt, s10_th_wt, dom_s10),
        ('ESM-MSR', 'combined'): (s10_th_cb, s10_th_cb, dom_s10),
        ('ESMC-6B-MSR σ=0.5', 'wt'): (e6b05_th_wt, e6b05_th_wt, dom_e6b05),
        ('ESMC-6B-MSR σ=0.5', 'combined'): (e6b05_th_cb, e6b05_th_cb, dom_e6b05),
        ('ESMC-6B-MSR', 'wt'): (e6b10_th_wt, e6b10_th_wt, dom_e6b10),
        ('ESMC-6B-MSR', 'combined'): (e6b10_th_cb, e6b10_th_cb, dom_e6b10),
    }

    rows = []
    for (m_key, view), (th_v, th_raw_v, dom_v) in th_dom.items():
        sm = _agg_pg(pa[(m_key, view, 'sm')])
        rm = _agg_pg(pa[(m_key, view, 'rm')])
        rows.append(dict(
            schema_version=CACHE_SCHEMA_VERSION,
            model=m_key,
            view=view,
            thermo=th_v,
            thermo_raw_ptmul_comb=th_raw_v,
            dom=dom_v,
            nonstab_rhomean=rm['nonstab4'],
            biophys2_rhomean=rm['biophys2'],
            func3_rhomean=rm['func3'],
            pg5_rhomean=rm['pg5'],
            nonstab_seedmean=sm['nonstab4'],
            biophys2_seedmean=sm['biophys2'],
            func3_seedmean=sm['func3'],
            pg5_seedmean=sm['pg5'],
        ))

    out_df = pd.DataFrame(rows)
    atomic_to_csv(out_df, cache_p, index=False, float_format='%.6f')
    return out_df.set_index(['model', 'view'])


def draw_wt_combined_pair(
    ax,
    x_wt: float,
    y_wt: float,
    x_comb: float,
    y_comb: float,
    *,
    color: str,
    s_solid: float,
    s_hollow: float | None = None,
    marker: str = 's',
    solid_edge: str = '#ffffff',
    solid_lw: float = 0.85,
    hollow_edge: str | None = None,
    hollow_lw: float = 1.35,
    z_link: int = 8,
    z_hollow: int = 9,
    z_solid: int = 10,
    draw_solid: bool = True,
    draw_hollow: bool = True,
    connect: bool = True,
) -> None:
    """Render WT-view (hollow) and Combined/Dual-view (solid) markers cleanly, even at sub-marker spacing."""
    h_edge = hollow_edge if hollow_edge is not None else color
    s_h = float(s_hollow if s_hollow is not None else s_solid * 0.92)

    # Measure point-space separation (independent of figure DPI) to detect near-coincident pairs
    p_wt = ax.transData.transform((x_wt, y_wt))
    p_cb = ax.transData.transform((x_comb, y_comb))
    dpi = ax.figure.dpi if ax.figure is not None else 100.0
    dist_pt = float(np.hypot(p_cb[0] - p_wt[0], p_cb[1] - p_wt[1])) * 72.0 / float(dpi)

    if connect and draw_solid and draw_hollow and dist_pt >= 3.0:
        ax.plot(
            [x_wt, x_comb], [y_wt, y_comb],
            color=color, lw=0.80, ls='-', alpha=0.52, zorder=z_link,
        )

    if draw_hollow:
        if draw_solid and dist_pt < 3.0:
            # Nearly coincident (e.g. Thermo x Domainome for ESM-MSR): render concentric outer hollow square
            ax.scatter(
                x_wt, y_wt, s=s_solid * 1.95, marker=marker,
                facecolor='none', edgecolor=h_edge, linewidth=hollow_lw, zorder=max(z_solid, z_hollow) + 1,
            )
        else:
            ax.scatter(
                x_wt, y_wt, s=s_h, marker=marker,
                facecolor='#ffffff', edgecolor=h_edge, linewidth=hollow_lw, zorder=z_hollow,
            )

    if draw_solid:
        sz_use = s_solid * 0.72 if (draw_hollow and dist_pt < 3.0) else s_solid
        ax.scatter(
            x_comb, y_comb, s=sz_use, marker=marker,
            facecolor=color, edgecolor=solid_edge, linewidth=solid_lw, zorder=z_solid,
        )


def wt_combined_legend_handles(*, markersize: float = 6.2) -> list[Line2D]:
    """Legend handles explaining hollow WT-view (additive) vs. solid combined (Dual-view) markers."""
    return [
        Line2D(
            [0], [0], marker='s', color='none', markerfacecolor='#ffffff',
            markeredgecolor='#333333', markeredgewidth=1.3, markersize=markersize,
            label='WT-view / additive (ProSST, ESM-MSR)',
        ),
        Line2D(
            [0], [0], marker='s', color='none', markerfacecolor='#333333',
            markeredgecolor='#ffffff', markeredgewidth=0.6, markersize=markersize + 0.3,
            label='Combined / Dual-view (ProSST, ESM-MSR)',
        ),
    ]
