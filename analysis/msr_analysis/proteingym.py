"""Authoritative ProteinGym loader, 176-assay holdout filter, joint [assay × seed] bootstrapper, and σ panel plotter.

Eliminates circular imports across ``01_summary``, ``05_proteingym``, ``22``, ``23``, ``98``,
``proteingym/p0_sigma``, ``combined_vs_wt``, ``ablation_vs_p0``, and ``leak_audit/22``.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .boot import ci
from .heldout import excluded
from .models import CATEGORY_COLOR
from .paths import (
    CACHE,
    ESM3_S0_PGYM_COMB,
    ESM3_S0_PGYM_WT,
    ESM_MSR_S0_PGYM_COMB,
    ESM_MSR_S0_PGYM_WT,
    ESM_MSR_S0_UNMASKED_PGYM_COMB,
    ESM_MSR_S0_UNMASKED_PGYM_WT,
    FINAL_BENCH,
    FINAL_PGYM_COMB,
    FINAL_PGYM_COMB_S025,
    FINAL_PGYM_COMB_S05,
    FINAL_PGYM_COMB_S075,
    FINAL_PGYM_WT,
    FINAL_PGYM_WT_S025,
    FINAL_PGYM_WT_S05,
    FINAL_PGYM_WT_S075,
    FINAL_PGYM_XMASK,
    MSR,
    PGYM,
    PGYM_REF_CSV,
    PUBLIC,
    REFERENCE,
    RETRAINED,
    atomic_pickle_dump,
    atomic_to_csv,
    esm3_catalog_file,
    resolve_bench_family_dir,
    resolve_family_dir,
)
from .stats import bonferroni, boot_pvalue, fmt_p, holm, seed_sd

PG_CATEGORIES = ('Stability', 'Expression', 'Activity', 'Binding', 'OrganismalFitness')
PG_CATEGORIES_ALPHA = ('Activity', 'Binding', 'Expression', 'OrganismalFitness', 'Stability')
CATS = list(PG_CATEGORIES_ALPHA)
PG_CATEGORY_LABEL = {
    'Stability': 'Stability',
    'Expression': 'Expression / abundance',
    'Activity': 'Activity',
    'Binding': 'Binding',
    'OrganismalFitness': 'Organismal fitness',
}
PG_CATEGORY_SHORT = {
    'Stability': 'Stability',
    'Expression': 'Expression',
    'Activity': 'Activity',
    'Binding': 'Binding',
    'OrganismalFitness': 'Org. fitness',
}
PG_DROP = frozenset({
    'BRCA1_HUMAN_Findlay_2018',
    'BRCA2_HUMAN_Erwood_2022_HEK293T',
    'POLG_CXB3N_Mattenberger_2021',
    'SCN5A_HUMAN_Glazer_2019',
})
PG_STAB_LEAK = frozenset({'ESMtherm', 'ESM3ΔG'})
SUPPLEMENT_PG = ('ESMtherm',)
SEEDS = (1, 2, 3)
SIGMAS = tuple(
    sg
    for sg, req in (
        (0.0, True),
        (0.25, (resolve_family_dir(FINAL_PGYM_WT_S025, 'FINAL_p0') / 's1').is_dir()),
        (0.5, True),
        (0.75, (resolve_family_dir(FINAL_PGYM_WT_S075, 'FINAL_p0') / 's1').is_dir()),
        (1.0, True),
    )
    if req
)

_SEEDS_CACHE_VERSION = 11
_SIGMA_CACHE_VERSION = 8
_ASSAY_META_CACHE: dict[str, tuple[bool, bool]] = {}


# ----------------------------------------------------------------------------------------------
# Reference metadata & canonical 176 held-out assay filter (zero PG_DROP length exclusions)
# ----------------------------------------------------------------------------------------------
def pgym_reference(
    heldout: bool = True,
    drop_large: bool = False,
    include_fallback_small: bool = True,
) -> pd.DataFrame:
    """Return ProteinGym assay metadata DataFrame indexed by ``DMS_id``.

    Columns: ``category``, ``uniprot``, ``homologous`` (4-part training-overlap rule), ``dropped_large`` (``PG_DROP``).
    With defaults ``(heldout=True, drop_large=False)``, returns the canonical **176 held-out assays**
    (``217 - 41`` homologous; ``Activity=38, Binding=13, Expression=18, OrganismalFitness=70, Stability=37``).
    Passing ``drop_large=True, include_fallback_small=False`` recovers the legacy 173-assay subset.
    """
    hom = excluded('proteingym')
    if PGYM_REF_CSV.exists():
        raw = pd.read_csv(PGYM_REF_CSV).set_index('DMS_id')
        df = pd.DataFrame({
            'category': raw['coarse_selection_type'].astype(str),
            'uniprot': raw['UniProt_ID'].astype(str) if 'UniProt_ID' in raw.columns else '',
        }, index=raw.index.astype(str))
    else:
        all_m = pd.read_csv(PGYM / 'pgym_all_models_per_dms.csv').set_index('DMS_id')
        df = pd.DataFrame({
            'category': all_m['category'].astype(str),
            'uniprot': [str(idx).split('_')[0] for idx in all_m.index],
        }, index=all_m.index.astype(str))
    df['homologous'] = df.index.isin(hom)
    df['dropped_large'] = df.index.isin(PG_DROP)

    mask = np.ones(len(df), dtype=bool)
    if heldout:
        mask &= ~df['homologous'].to_numpy()
    if drop_large and not include_fallback_small:
        mask &= ~df['dropped_large'].to_numpy()
    return df.loc[mask].copy()


def heldout_assay_ids(include_fallback_small: bool = True) -> list[str]:
    """Return the canonical list of held-out ProteinGym ``DMS_id``s (176 by default; 173 if ``include_fallback_small=False``)."""
    return list(pgym_reference(heldout=True, drop_large=not include_fallback_small, include_fallback_small=include_fallback_small).index)


def heldout_category_counts(include_fallback_small: bool = True) -> dict[str, int]:
    """Return ``{category: count}`` for the held-out ProteinGym assays (sums to 176 by default)."""
    ref = pgym_reference(heldout=True, drop_large=not include_fallback_small, include_fallback_small=include_fallback_small)
    vc = ref['category'].value_counts()
    return {c: int(vc.get(c, 0)) for c in PG_CATEGORIES_ALPHA}


def format_category_labels(
    counts: dict[str, int] | None = None,
    unfiltered_counts: dict[str, int] | None = None,
    multiline: bool = True,
) -> dict[str, str]:
    """Build dynamic axis/header labels with exact assay counts (e.g. ``'Activity\\n(38)'``, ``'DMS mean\\n(176/217)'``)."""
    if counts is None:
        counts = heldout_category_counts(include_fallback_small=True)
    if unfiltered_counts is None:
        unfilt_ref = pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
        vc = unfilt_ref['category'].value_counts()
        unfiltered_counts = {c: int(vc.get(c, 0)) for c in PG_CATEGORIES_ALPHA}
    sep = '\n' if multiline else ' '
    out = {}
    for c in PG_CATEGORIES_ALPHA:
        short = PG_CATEGORY_SHORT[c]
        n = counts.get(c, 0)
        nu = unfiltered_counts.get(c, n)
        cnt_txt = f'({n}/{nu})' if n != nu and not multiline else f'({n})'
        out[c] = f'{short}{sep}{cnt_txt}'
    tot = sum(counts.values())
    tot_u = sum(unfiltered_counts.values())
    out['PG avg'] = 'PG avg'
    out['DMS mean'] = f'DMS mean{sep}({tot}/{tot_u})' if tot != tot_u else f'DMS mean{sep}({tot})'
    return out


# ----------------------------------------------------------------------------------------------
# Per-assay file discovery & Spearman scoring
# ----------------------------------------------------------------------------------------------
def _safe_rho(pred, y) -> float:
    p = np.asarray(pred, dtype=float)
    t = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(t)
    if ok.sum() < 3:
        return np.nan
    p, t = p[ok], t[ok]
    if np.ptp(p) == 0 or np.ptp(t) == 0:
        return np.nan
    return float(spearmanr(p, t)[0])


def assay_has_multi(dms_id: str) -> tuple[bool, bool]:
    """Return ``(has_multi, has_double)`` for ProteinGym assay ``dms_id``."""
    if dms_id in _ASSAY_META_CACHE:
        return _ASSAY_META_CACHE[dms_id]
    cands = [
        RETRAINED / 'thermompnn' / 'predictions' / 'single_additive' / 'seed1' / 'proteingym' / f'{dms_id}.csv',
        resolve_family_dir(FINAL_PGYM_WT, 'FINAL_p0') / 's1' / f'{dms_id}.csv',
        resolve_family_dir(FINAL_PGYM_COMB, 'FINAL_p0') / 's1' / f'{dms_id}.csv',
    ]
    for p in cands:
        if p.exists():
            hdr = set(pd.read_csv(p, nrows=0).columns)
            if 'n_mut' in hdr:
                nm = pd.read_csv(p, usecols=['n_mut'])['n_mut'].to_numpy()
            elif 'mutant' in hdr:
                nm = pd.read_csv(p, usecols=['mutant'])['mutant'].astype(str).str.count(':').to_numpy() + 1
            else:
                continue
            res = (bool((nm > 1).any()), bool((nm == 2).any()))
            _ASSAY_META_CACHE[dms_id] = res
            return res
    return (False, False)


def _wt_csv_path(family: str, seed: int, dms_id: str, sigma: float = 1.0, include_fallback_small: bool = False) -> Path | None:
    if '@' in family:
        fam = family.split('@', 1)[0]
        p = resolve_family_dir(FINAL_PGYM_XMASK, fam) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() else None
    sg = float(sigma)
    if sg == 0.0:
        # Canonical independent-masked ESM3-small-open true zero-shot (pLDDT=1.0, calibration disabled)
        p = ESM3_S0_PGYM_WT / f'{dms_id}.csv'
        if p.exists():
            return p
        fb = ESM3_S0_PGYM_COMB / f'{dms_id}.csv'
        return fb if fb.exists() else None
    if sg == 0.25:
        p = resolve_family_dir(FINAL_PGYM_WT_S025, family) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() else None
    if sg == 0.5:
        p = resolve_family_dir(FINAL_PGYM_WT_S05, family) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() else None
    if sg == 0.75:
        p = resolve_family_dir(FINAL_PGYM_WT_S075, family) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() else None
    cands = []
    if family in ('FINAL_p0', 'esm-msr') and seed == 1 and os.environ.get('MSR_PGYM_P0_WT'):
        cands.append(Path(os.environ['MSR_PGYM_P0_WT']).expanduser() / f'{dms_id}.csv')
    cands.extend([
        resolve_family_dir(FINAL_PGYM_WT, family) / f's{seed}' / f'{dms_id}.csv',
        resolve_family_dir(FINAL_PGYM_COMB, family) / f's{seed}' / f'{dms_id}.csv',
    ])
    for p in cands:
        if p.exists() and 'wt_lora_pred' in set(pd.read_csv(p, nrows=0).columns):
            return p
    return None


def _comb_csv_path(family: str, seed: int, dms_id: str, sigma: float = 1.0) -> Path | None:
    if '@' in family:
        return None
    sg = float(sigma)
    if sg == 0.0:
        # Canonical independent-masked ESM3-small-open true zero-shot (pLDDT=1.0, calibration disabled)
        p = ESM3_S0_PGYM_COMB / f'{dms_id}.csv'
        return p if p.exists() and 'combined_pred' in set(pd.read_csv(p, nrows=0).columns) else None
    if sg == 0.25:
        p = resolve_family_dir(FINAL_PGYM_COMB_S025, family) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() and 'combined_pred' in set(pd.read_csv(p, nrows=0).columns) else None
    if sg == 0.5:
        p = resolve_family_dir(FINAL_PGYM_COMB_S05, family) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() and 'combined_pred' in set(pd.read_csv(p, nrows=0).columns) else None
    if sg == 0.75:
        p = resolve_family_dir(FINAL_PGYM_COMB_S075, family) / f's{seed}' / f'{dms_id}.csv'
        return p if p.exists() and 'combined_pred' in set(pd.read_csv(p, nrows=0).columns) else None
    cands = []
    if family in ('FINAL_p0', 'esm-msr') and seed == 1 and os.environ.get('MSR_PGYM_P0_COMB'):
        cands.append(Path(os.environ['MSR_PGYM_P0_COMB']).expanduser() / f'{dms_id}.csv')
    cands.append(resolve_family_dir(FINAL_PGYM_COMB, family) / f's{seed}' / f'{dms_id}.csv')
    # Dual-pass-only antisymmetric architectures (e.g. FINAL_p0_frozen_antisym) store their native
    # combined_pred output under FINAL_PGYM_WT rather than FINAL_PGYM_COMB.
    from .final_runs import ALWAYS_COMB_FAMS
    if family in ALWAYS_COMB_FAMS:
        cands.append(resolve_family_dir(FINAL_PGYM_WT, family) / f's{seed}' / f'{dms_id}.csv')
    for p in cands:
        if not p.exists():
            continue
        hdr = set(pd.read_csv(p, nrows=0).columns)
        if 'combined_pred' in hdr or ('wt_lora_pred' in hdr and 'mt_lora_pred' in hdr):
            return p
    return None


def _score_msr_csv(path: Path, head: str) -> float:
    hdr = set(pd.read_csv(path, nrows=0).columns)
    if 'DMS_score' not in hdr:
        return np.nan
    if head == 'wt':
        if 'wt_lora_pred' not in hdr:
            return np.nan
        d = pd.read_csv(path, usecols=['wt_lora_pred', 'DMS_score'])
        return _safe_rho(d['wt_lora_pred'].to_numpy(), d['DMS_score'].to_numpy())
    use = [c for c in ('combined_pred', 'wt_lora_pred', 'mt_lora_pred', 'DMS_score') if c in hdr]
    d = pd.read_csv(path, usecols=use)
    if 'combined_pred' in d:
        pred = d['combined_pred'].to_numpy(dtype=float)
    elif 'wt_lora_pred' in d and 'mt_lora_pred' in d:
        pred = 0.5 * (d['wt_lora_pred'].to_numpy(dtype=float) + d['mt_lora_pred'].to_numpy(dtype=float))
    else:
        return np.nan
    return _safe_rho(pred, d['DMS_score'].to_numpy(dtype=float))


def load_final_pgym_seeds(
    family: str = 'FINAL_p0',
    mode: str = 'deployed',
    sigma: float = 1.0,
    dms_ids=None,
    seeds=SEEDS,
    heldout: bool = True,
    include_fallback_small: bool = True,
) -> pd.DataFrame:
    """Return ``(n_assays, len(seeds))`` DataFrame of per-DMS Spearman rhos for ``family``.

    ``mode``:
      - ``'wt'``: WT head on all assays.
      - ``'comb'``: Dual-view combined prediction (``NaN`` where no combined run exists).
      - ``'deployed'``: combined prediction on multi-mutant assays (falling back to WT head only when no seed
        has a combined file for that assay), and WT head on single-mutant assays.
    """
    if mode not in ('wt', 'comb', 'deployed'):
        raise ValueError(f"mode must be 'wt', 'comb', or 'deployed', got {mode!r}")
    if dms_ids is None:
        dms_ids = list(pgym_reference(heldout=heldout, drop_large=not include_fallback_small, include_fallback_small=include_fallback_small).index)
    dms_ids = list(dms_ids)
    seeds = tuple(seeds) if float(sigma) != 0.0 else (1,)
    out = pd.DataFrame(np.nan, index=pd.Index(dms_ids, name='DMS_id'), columns=list(seeds), dtype=float)

    for dms in dms_ids:
        if mode == 'wt':
            for s in seeds:
                p = _wt_csv_path(family, s, dms, sigma=sigma, include_fallback_small=include_fallback_small)
                if p is not None:
                    out.loc[dms, s] = _score_msr_csv(p, 'wt')
        elif mode == 'comb':
            for s in seeds:
                p = _comb_csv_path(family, s, dms, sigma=sigma)
                if p is not None:
                    out.loc[dms, s] = _score_msr_csv(p, 'comb')
        else:
            has_mm, _ = assay_has_multi(dms)
            if has_mm:
                comb_vals = {}
                for s in seeds:
                    p = _comb_csv_path(family, s, dms, sigma=sigma)
                    if p is not None:
                        v = _score_msr_csv(p, 'comb')
                        if np.isfinite(v):
                            comb_vals[s] = v
                if comb_vals:
                    for s, v in comb_vals.items():
                        out.loc[dms, s] = v
                    continue
            for s in seeds:
                p = _wt_csv_path(family, s, dms, sigma=sigma, include_fallback_small=include_fallback_small)
                if p is not None:
                    out.loc[dms, s] = _score_msr_csv(p, 'wt')
    return out


# ----------------------------------------------------------------------------------------------
# Sigma = {0.0, 0.5, 1.0} ProteinGym loader & paired property panel
# ----------------------------------------------------------------------------------------------
def load_sigma_pgym(
    dms_ids=None,
    heldout: bool = True,
    drop_large: bool = False,
    include_fallback_small: bool = True,
    include_dms3: bool = False,
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict[tuple[str, float], pd.DataFrame]]:
    """Compute (or load cached) per-assay Spearman rhos across ``sigma in (0.0, 0.5, 1.0)`` (WT & deployed).

    Returns ``(summary_df, per_seed_dict)`` where ``per_seed_dict[(readout, sigma)]`` holds per-seed rhos
    indexed by ``assay`` so bootstrap tests can resample both assays and triplicate seeds jointly.
    """
    cache_pkl = CACHE / 'pgym_sigma_seeds_v2.pkl'
    all_ref = pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)

    full_df, full_seeds = None, None
    if cache_pkl.exists() and not refresh:
        with open(cache_pkl, 'rb') as fh:
            cached = pickle.load(fh)
        if isinstance(cached, dict) and cached.get('version') == _SIGMA_CACHE_VERSION:
            full_df, full_seeds = cached['summary'], cached['per_seed']

    if full_df is None:
        all_ids = list(all_ref.index)
        per_seed: dict[tuple[str, float], dict[str, list[float]]] = {
            (rd, sg): {} for rd in ('wt', 'deployed') for sg in SIGMAS
        }
        rows = []
        for dms in all_ids:
            r_meta = all_ref.loc[dms]
            # Load variants intersected across all 3 sigmas per seed, matching pgsigma.load_assay / load_assay_dep
            wt_s, dep_s, heads_s, n_rows, has_mm = {sg: [] for sg in SIGMAS}, {sg: [] for sg in SIGMAS}, [], None, False
            fb_used = []
            for sg in (1.0, 0.0):
                p_prim = _wt_csv_path('FINAL_p0', 1, dms, sigma=sg, include_fallback_small=False)
                p_fb = _wt_csv_path('FINAL_p0', 1, dms, sigma=sg, include_fallback_small=True)
                if p_prim is None and p_fb is not None:
                    fb_used.append(str(sg))
            core_sigs = (0.0, 0.5, 1.0)
            opt_sigs = tuple(sg for sg in SIGMAS if sg not in core_sigs)
            for sd in SEEDS:
                w_paths = {sg: _wt_csv_path('FINAL_p0', sd, dms, sigma=sg, include_fallback_small=True) for sg in SIGMAS}
                if not all(w_paths[sg] is not None and w_paths[sg].exists() for sg in core_sigs):
                    continue
                joined = None
                for sg in core_sigs:
                    p = w_paths[sg]
                    d = pd.read_csv(p, usecols=['mutant', 'DMS_score', 'wt_lora_pred']).drop_duplicates('mutant')
                    d = d.rename(columns={'wt_lora_pred': f'w_{sg}', 'DMS_score': 'y'}).set_index('mutant')
                    joined = d if joined is None else joined.join(d[[f'w_{sg}']], how='inner')
                for sg in opt_sigs:
                    p = w_paths[sg]
                    if p is not None and p.exists():
                        d = pd.read_csv(p, usecols=['mutant', 'wt_lora_pred']).drop_duplicates('mutant')
                        d = d.rename(columns={'wt_lora_pred': f'w_{sg}'}).set_index('mutant')
                        joined = joined.join(d[[f'w_{sg}']], how='left')
                    else:
                        joined[f'w_{sg}'] = np.nan
                joined = joined.reset_index()
                if len(joined) < 3:
                    continue
                n_rows = len(joined) if n_rows is None else n_rows
                has_mm = bool(joined['mutant'].astype(str).str.contains(':').any())
                for sg in SIGMAS:
                    wt_s[sg].append(_safe_rho(joined[f'w_{sg}'].to_numpy(), joined['y'].to_numpy()))

                dep_frame = joined.copy()
                h_map = {}
                for sg in SIGMAS:
                    if not np.isfinite(dep_frame[f'w_{sg}'].to_numpy(dtype=float)).any():
                        dep_frame[f'd_{sg}'] = np.nan
                        h_map[sg] = 'missing'
                        continue
                    cp = _comb_csv_path('FINAL_p0', sd, dms, sigma=sg) if has_mm else None
                    if cp is not None:
                        hdr = set(pd.read_csv(cp, nrows=0).columns)
                        if 'combined_pred' in hdr:
                            cd = pd.read_csv(cp, usecols=['mutant', 'combined_pred']).drop_duplicates('mutant').set_index('mutant')['combined_pred'].rename(f'c_{sg}')
                            how_j = 'inner' if sg in core_sigs else 'left'
                            dep_frame = dep_frame.join(cd, on='mutant', how=how_j)
                            dep_frame[f'd_{sg}'] = dep_frame[f'c_{sg}']
                            h_map[sg] = 'combined'
                            continue
                    dep_frame[f'd_{sg}'] = dep_frame[f'w_{sg}']
                    h_map[sg] = 'wt_fallback' if has_mm else 'wt'
                for sg in SIGMAS:
                    dep_s[sg].append(_safe_rho(dep_frame[f'd_{sg}'].to_numpy(), dep_frame['y'].to_numpy()))
                heads_s.append(h_map)

            if not heads_s:
                continue
            row = dict(
                assay=dms,
                source='ProteinGym',
                uniprot=r_meta['uniprot'],
                category=r_meta['category'],
                n=int(n_rows or 0),
                train_overlap=bool(r_meta['homologous']),
                leaked=bool(r_meta['homologous']),
                dropped_large=bool(r_meta['dropped_large']),
                fallback=' '.join(fb_used),
                has_multi=has_mm,
                n_seeds=len(heads_s),
            )
            for sg in SIGMAS:
                w_vals = wt_s[sg] if sg != 0.0 else wt_s[sg][:1]
                per_seed[('wt', sg)][dms] = w_vals
                with np.errstate(invalid='ignore'):
                    row[f'rho_{sg}'] = float(np.nanmean(w_vals)) if np.isfinite(w_vals).any() else np.nan
                ks = [i for i, h in enumerate(heads_s) if h[sg] == 'combined'] or list(range(len(heads_s)))
                d_vals = [dep_s[sg][i] for i in ks]
                if sg == 0.0:
                    d_vals = d_vals[:1]
                per_seed[('deployed', sg)][dms] = d_vals
                with np.errstate(invalid='ignore'):
                    row[f'rho_dep_{sg}'] = float(np.nanmean(d_vals)) if np.isfinite(d_vals).any() else np.nan
                row[f'dep_head_{sg}'] = heads_s[ks[0]][sg]
            rows.append(row)

        # Also score DMS3 benchmark sets for optional inclusion
        from .registry import DMS3
        for name in DMS3:
            wt_s = {sg: [] for sg in SIGMAS}
            n_set = None
            for sd in SEEDS:
                p0_dir = resolve_bench_family_dir(name, 'FINAL_p0', sd)
                files = {
                    1.0: p0_dir / 'best.ckpt_sigma1.0_unmasked_predictions.csv',
                    0.5: p0_dir / 'best.ckpt_sigma0.5_unmasked_predictions.csv',
                    0.0: esm3_catalog_file(name, 'independent'),
                }
                if not all(f.exists() for f in files.values()):
                    continue
                joined = None
                for sg, f in files.items():
                    d = pd.read_csv(f, usecols=['id', 'ddG_ML', 'wt_lora_pred']).drop_duplicates('id')
                    d = d.rename(columns={'wt_lora_pred': f'w_{sg}', 'ddG_ML': 'y'}).set_index('id')
                    joined = d if joined is None else joined.join(d[[f'w_{sg}']], how='inner')
                n_set = len(joined) if n_set is None else n_set
                for sg in SIGMAS:
                    if f'w_{sg}' in joined.columns:
                        wt_s[sg].append(_safe_rho(joined[f'w_{sg}'].to_numpy(), joined['y'].to_numpy()))
                    else:
                        wt_s[sg].append(np.nan)
            if wt_s[1.0]:
                r_dms = dict(
                    assay=name, source='DMS benchmark', uniprot=name.split('_Faure')[0].split('_Kung')[0],
                    category='DMS benchmark', n=int(n_set or 0), train_overlap=False, leaked=False,
                    dropped_large=False, fallback='', has_multi=False, n_seeds=len(wt_s[1.0]),
                )
                for sg in SIGMAS:
                    vals = wt_s[sg] if sg != 0.0 else wt_s[sg][:1]
                    per_seed[('wt', sg)][name] = vals
                    per_seed[('deployed', sg)][name] = vals
                    with np.errstate(invalid='ignore'):
                        mv = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
                    r_dms[f'rho_{sg}'] = r_dms[f'rho_dep_{sg}'] = mv
                    r_dms[f'dep_head_{sg}'] = 'wt' if np.isfinite(mv) else 'missing'
                rows.append(r_dms)

        full_df = pd.DataFrame(rows)
        full_seeds = {}
        for key, dmap in per_seed.items():
            max_s = max((len(v) for v in dmap.values()), default=1)
            mat = pd.DataFrame(
                {a: list(v) + [np.nan] * (max_s - len(v)) for a, v in dmap.items()},
                index=[f's{i + 1}' for i in range(max_s)],
            ).T
            full_seeds[key] = mat
        atomic_pickle_dump({'version': _SIGMA_CACHE_VERSION, 'summary': full_df, 'per_seed': full_seeds}, cache_pkl)

    sub = full_df.copy()
    if not include_dms3:
        sub = sub[sub['source'] == 'ProteinGym'].copy()
    if dms_ids is not None:
        keep_set = set(dms_ids)
        sub = sub[sub['assay'].isin(keep_set)].copy()
    else:
        if heldout:
            sub = sub[~sub['train_overlap'].astype(bool)].copy()
        if drop_large and not include_fallback_small:
            sub = sub[~sub['dropped_large'].astype(bool)].copy()
    sub = sub.reset_index(drop=True)
    for sg in SIGMAS:
        if sg > 0.0 and f'rho_dep_{sg}' in sub.columns:
            sub[f'd_{sg}'] = sub[f'rho_dep_{sg}'] - sub['rho_dep_0.0']
    kept_assays = list(sub['assay'])
    sub_seeds = {k: df.reindex(kept_assays) for k, df in full_seeds.items()}
    return sub, sub_seeds


# ----------------------------------------------------------------------------------------------
# Full all-models ProteinGym scorer & joint [category-stratified assay × seed] bootstrapper
# ----------------------------------------------------------------------------------------------
PMPNN_RUNS = ('mpnn_score_s0', 'mpnn_score_s1', 'mpnn_score_s2')


def canonical_mut_key(s: pd.Series) -> pd.Series:
    """Canonicalize colon-separated multi-mutant keys by sorting tokens alphabetically.

    Guarantees order-invariant joins (e.g. ``K230F:Y229A`` == ``Y229A:K230F`` in
    ``SPG1_STRSG_Olson_2014``) without touching single-mutant strings.
    """
    raw = s.astype(str)
    has_colon = raw.str.contains(':', regex=False)
    if not has_colon.any():
        return raw
    out = raw.copy()
    out.loc[has_colon] = raw.loc[has_colon].map(lambda x: ':'.join(sorted(x.split(':'))))
    return out


def align_me2_preds(
    dm2: pd.DataFrame,
    ren_s: pd.Series,
    mut_s: pd.Series | None = None,
) -> np.ndarray:
    """Align MutateEverything Stage 2 ``ddg_pred`` onto a ProteinGym spine with order-invariant token keys.

    Negates ``ddg_pred`` to match the higher-is-fitter convention used across the analysis.
    """
    me_key = canonical_mut_key(dm2['mut_info'])
    ren_key = canonical_mut_key(ren_s)
    me_set = set(me_key)
    if mut_s is not None:
        mut_key = canonical_mut_key(mut_s)
        t_key = ren_key if ren_key.isin(me_set).mean() >= mut_key.isin(me_set).mean() else mut_key
    else:
        t_key = ren_key
    s_map = pd.Series(dm2['ddg_pred'].to_numpy(dtype=np.float64), index=me_key).groupby(level=0).first()
    return -t_key.map(s_map).to_numpy(dtype=np.float64)


def load_all_models_pgym(
    dms_ids=None,
    heldout: bool = False,
    drop_large: bool = False,
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute (or load cached) per-DMS Spearman rhos (seed means AND per-seed DataFrames) across all models.

    Returns ``(seed_mean_df, per_seed_by_model)`` where ``per_seed_by_model[model_name]`` has shape
    ``(n_assays, n_seeds)`` (3 columns for triplicate models, 1 column for single-run models).
    """
    from .external import EXT_ORDER
    all_models = list(EXT_ORDER) + list(SUPPLEMENT_PG) + ['ESM-MSR σ=0.5', 'ProSST published']

    cache_pkl = CACHE / 'pgym_all_models_seeds_v2.pkl'
    cache_csv = CACHE / 'pg_all_models.csv'
    ref_217 = pgym_reference(heldout=False, drop_large=False, include_fallback_small=True)
    base_ids = list(ref_217.index)

    mean_df, seeds_map = None, None
    if cache_pkl.exists() and not refresh:
        with open(cache_pkl, 'rb') as fh:
            cached = pickle.load(fh)
        if isinstance(cached, dict) and cached.get('version') == _SEEDS_CACHE_VERSION:
            mean_df, seeds_map = cached['mean_df'], cached['per_seed']

    if mean_df is None:
        a = pd.read_csv(PGYM / 'pgym_all_models_per_dms.csv').set_index('DMS_id')
        pub = pd.read_csv(PGYM / 'pgym_public_per_dms.csv').set_index('DMS_id')
        ro = pd.read_csv(PGYM / 'pgym_rosetta_singles_per_dms.csv').set_index('DMS_id')
        pm = pd.read_csv(PGYM / 'proteinmpnn_020_unmasked_fast_ensemble3_per_dms.csv').set_index('DMS_id')
        tmpd_ref = pd.read_csv(REFERENCE / 'pgym_thermompnn_corrected_s1_per_dms.csv').set_index('DMS_id')
        prosst_dir = PUBLIC / 'prosst' / 'proteingym'
        prosst_multi_dir = PUBLIC / 'prosst_multi' / 'dual_unmasked' / 'proteingym_multi'
        have_prosst_ours = all((prosst_dir / f'{d}.csv').exists() for d in base_ids)

        def _sd(*parts):
            return {k: RETRAINED.joinpath(*parts, f'seed{k}', 'proteingym') for k in SEEDS}

        tmp_sa_dir = _sd('thermompnn', 'predictions', 'single_additive')
        tmp_d_dir = _sd('thermompnn', 'predictions', 'epistatic_corrected')
        me1_dir = _sd('mutate_everything', 'predictions', 'stage1')
        me2_dir = _sd('mutate_everything', 'predictions', 'stage2')
        sp_dir = _sd('spurs', 'predictions')
        esm3dg_dir = PUBLIC / 'esm3dg' / 'proteingym'
        esmtherm_dir = PUBLIC / 'esmtherm' / 'proteingym'
        geo_dir = PUBLIC / 'geoddg' / 'faspr' / 'proteingym'

        def _align_me2(dm2, dt_spine):
            v2 = align_me2_preds(dm2, dt_spine['mut_type_renumbered'], dt_spine['mutant'])
            return _safe_rho(v2, dt_spine['DMS_score'].to_numpy(dtype=float))

        def _score_rowid_dir(folder, dms, y_full):
            fp = folder / f'{dms}.csv'
            if not fp.exists():
                return np.nan
            dp = pd.read_csv(fp, usecols=['row_id', 'pred'])
            rid = dp['row_id'].to_numpy(dtype=int)
            return _safe_rho(dp['pred'].to_numpy(dtype=float), y_full[rid])

        def _seed_vec(dirs, dms, pred_col):
            vals = []
            for k in SEEDS:
                f = dirs[k] / f'{dms}.csv'
                if f.exists():
                    d = pd.read_csv(f, usecols=[pred_col, 'DMS_score'])
                    vals.append(_safe_rho(d[pred_col].to_numpy(dtype=float), d['DMS_score'].to_numpy(dtype=float)))
                else:
                    vals.append(np.nan)
            return vals

        p0_dep = load_final_pgym_seeds('FINAL_p0', mode='deployed', sigma=1.0, dms_ids=base_ids, heldout=False)
        p0_s05 = load_final_pgym_seeds('FINAL_p0', mode='deployed', sigma=0.5, dms_ids=base_ids, heldout=False)

        per_model_rows: dict[str, dict[str, list[float]]] = {m: {} for m in all_models}
        meta_rows = {}
        for dms in base_ids:
            dt = pd.read_csv(
                tmp_sa_dir[1] / f'{dms}.csv',
                usecols=['mut_type_renumbered', 'mutant', 'n_mut', 'pred_single_additive', 'DMS_score'],
            )
            y_full = dt['DMS_score'].to_numpy(dtype=float)
            has_mm = bool((dt['n_mut'] > 1).any())
            has_dbl = bool((dt['n_mut'] == 2).any())
            has_comb_p0 = any(_comb_csv_path('FINAL_p0', k, dms, 1.0) is not None for k in SEEDS) if has_mm else False
            p0_head = 'combined' if (has_mm and has_comb_p0) else ('wt_fallback' if has_mm else 'wt')

            per_model_rows['ESM-MSR'][dms] = p0_dep.loc[dms].tolist()
            per_model_rows['ESM-MSR σ=0.5'][dms] = p0_s05.loc[dms].tolist()

            # ThermoMPNN / ThermoMPNN-D
            if has_dbl:
                d_seeds = []
                for k in SEEDS:
                    f = tmp_d_dir[k] / f'{dms}.csv'
                    if f.exists():
                        dtd = pd.read_csv(f, usecols=['n_mut', 'pred_single_additive', 'pred_combined', 'DMS_score'])
                        comb_t = np.where(dtd['n_mut'] == 2, dtd['pred_combined'], dtd['pred_single_additive'])
                        d_seeds.append(_safe_rho(comb_t, dtd['DMS_score'].to_numpy(dtype=float)))
                per_model_rows['ThermoMPNN'][dms] = d_seeds if d_seeds else [float(tmpd_ref.loc[dms, 'rho_tmpnnd'])]
            else:
                per_model_rows['ThermoMPNN'][dms] = _seed_vec(tmp_sa_dir, dms, 'pred_single_additive')

            # MutateEverything
            if has_mm:
                per_model_rows['MutateEverything'][dms] = [
                    _align_me2(pd.read_csv(me2_dir[k] / f'{dms}.csv', usecols=['mut_info', 'ddg_pred']), dt)
                    if (me2_dir[k] / f'{dms}.csv').exists() else np.nan
                    for k in SEEDS
                ]
            else:
                per_model_rows['MutateEverything'][dms] = _seed_vec(me1_dir, dms, 'pred_combined')

            # SPURS
            per_model_rows['SPURS'][dms] = _seed_vec(sp_dir, dms, 'SPURS_multi' if has_mm else 'SPURS_single_additive')

            # Zero-shot & public models
            per_model_rows['ProteinMPNN'][dms] = [float(pm.loc[dms, col]) for col in PMPNN_RUNS]
            pub_prosst = float(pub.loc[dms, 'ProSST-2048 rho_full'])
            per_model_rows['ProSST published'][dms] = [pub_prosst]
            # Canonical ProSST is WT-view additive across all ProteinGym assays (strictly Pareto-dominates Dual-view)
            per_model_rows['ProSST'][dms] = [_score_rowid_dir(prosst_dir, dms, y_full)] if have_prosst_ours else [pub_prosst]

            e3_file = ESM3_S0_PGYM_COMB / f'{dms}.csv'
            e3_wt_file = ESM3_S0_PGYM_WT / f'{dms}.csv'
            if has_mm and e3_file.exists():
                de3 = pd.read_csv(e3_file, usecols=['combined_pred', 'DMS_score'])
                e3_val, e3_head = _safe_rho(de3['combined_pred'].to_numpy(), de3['DMS_score'].to_numpy()), 'combined'
            elif e3_wt_file.exists():
                de3 = pd.read_csv(e3_wt_file, usecols=['wt_lora_pred', 'DMS_score'])
                e3_val, e3_head = _safe_rho(de3['wt_lora_pred'].to_numpy(), de3['DMS_score'].to_numpy()), 'wt'
            else:
                e3_wt_col = 'ESM-MSR WT eps=0' if 'ESM-MSR WT eps=0' in a.columns else 'ESM-MSR WT sigma=0'
                e3_val, e3_head = float(a.loc[dms, e3_wt_col]), 'wt'
            per_model_rows['ESM3-small-open'][dms] = [e3_val]

            per_model_rows['GeoDDG-3D'][dms] = [_score_rowid_dir(geo_dir, dms, y_full)]
            per_model_rows['ESM3ΔG'][dms] = [_score_rowid_dir(esm3dg_dir, dms, y_full)]
            per_model_rows['ESMtherm'][dms] = [_score_rowid_dir(esmtherm_dir, dms, y_full)]
            if dms in ro.index and all(f'rho_{s}' in ro.columns for s in SEEDS):
                per_model_rows['Rosetta'][dms] = [float(ro.loc[dms, f'rho_{s}']) for s in SEEDS]
            else:
                per_model_rows['Rosetta'][dms] = [float(ro.loc[dms, 'rho']) if dms in ro.index else np.nan]
            meta_rows[dms] = {
                'category': str(ref_217.loc[dms, 'category']),
                'uniprot': str(ref_217.loc[dms, 'uniprot']),
                'homologous': bool(ref_217.loc[dms, 'homologous']),
                'has_multi': has_mm,
                'has_double': has_dbl,
                'msr_p0_head': p0_head,
                'esm3_0_head': e3_head,
            }

        seeds_map = {}
        mean_cols = {}
        for m, rmap in per_model_rows.items():
            max_s = max(len(v) for v in rmap.values())
            sdf = pd.DataFrame(
                {d: list(v) + [np.nan] * (max_s - len(v)) for d, v in rmap.items()},
                index=[f's{i + 1}' for i in range(max_s)],
            ).T
            seeds_map[m] = sdf
            with np.errstate(invalid='ignore'):
                mean_cols[m] = pd.Series(np.nanmean(sdf.to_numpy(dtype=float), axis=1), index=sdf.index)

        mean_df = pd.DataFrame.from_dict(meta_rows, orient='index')
        for m, ser in mean_cols.items():
            mean_df[m] = ser
        mean_df.index.name = 'DMS_id'
        atomic_pickle_dump({'version': _SEEDS_CACHE_VERSION, 'mean_df': mean_df, 'per_seed': seeds_map}, cache_pkl)
        atomic_to_csv(mean_df, cache_csv)

    ref_all = pgym_reference(heldout=False)
    if 'uniprot' not in mean_df.columns:
        mean_df = mean_df.copy()
        mean_df.insert(1, 'uniprot', ref_all['uniprot'].reindex(mean_df.index).astype(str))
    target_ids = list(dms_ids) if dms_ids is not None else list(
        pgym_reference(heldout=heldout, drop_large=drop_large, include_fallback_small=not drop_large).index
    )
    out_mean = mean_df.reindex(target_ids).copy()
    out_seeds = {m: sdf.reindex(target_ids).copy() for m, sdf in seeds_map.items()}
    return out_mean, out_seeds


def resolve_uniprots(index: pd.Index, uniprots: pd.Series | None = None) -> pd.Series:
    """Resolve ``UniProt_ID`` for each ProteinGym ``DMS_id``.

    Uses ``uniprots`` when provided; otherwise looks up official ``UniProt_ID`` from
    ``pgym_reference(heldout=False)`` whenever all index entries are known ProteinGym ``DMS_id``s,
    falling back to assay-level identity (1 assay = 1 unit) for synthetic test indices.
    """
    if uniprots is not None:
        return uniprots.reindex(index).astype(str)
    try:
        ref = pgym_reference(heldout=False)['uniprot'].astype(str)
        if len(index) and index.isin(ref.index).all():
            return ref.reindex(index).astype(str)
    except Exception:
        pass
    return pd.Series(index.astype(str), index=index)


def _build_uniprot_category_units(
    cats_ser: pd.Series,
    up_ser: pd.Series,
) -> tuple[dict[str, list[np.ndarray]], np.ndarray, list[np.ndarray]]:
    """Group assay integer positions into official ProteinGym ``(UniProt_ID, Selection Type)`` units.

    Returns ``(unit_idx_by_cat, unit_cat_names, unit_row_groups)`` where ``unit_row_groups`` is a list
    of 1-D integer index arrays into ``cats_ser`` (one per unique ``(category, uniprot)`` pair,
    deterministically ordered by ``PG_CATEGORIES_ALPHA`` then sorted ``uniprot``).
    """
    cats_arr = cats_ser.astype(str).to_numpy()
    ups_arr = up_ser.astype(str).to_numpy()
    unit_row_groups: list[np.ndarray] = []
    unit_idx_by_cat: dict[str, list[int]] = {}
    for c in PG_CATEGORIES_ALPHA:
        c_rows = np.flatnonzero(cats_arr == c)
        u_indices: list[int] = []
        if len(c_rows):
            for u in sorted(set(ups_arr[c_rows])):
                rows_u = c_rows[ups_arr[c_rows] == u]
                u_indices.append(len(unit_row_groups))
                unit_row_groups.append(rows_u)
        unit_idx_by_cat[c] = np.asarray(u_indices, dtype=int)
    return unit_idx_by_cat, np.asarray([len(g) for g in unit_row_groups], dtype=float), unit_row_groups


def collapse_by_uniprot_category(
    values: pd.Series | pd.DataFrame | np.ndarray,
    categories: pd.Series,
    uniprots: pd.Series | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[np.ndarray]]:
    """Collapse per-assay scores into ``(n_units, n_seeds)`` official ``(UniProt_ID, category)`` means."""
    cats_ser = categories.astype(str)
    up_ser = resolve_uniprots(cats_ser.index, uniprots)
    unit_idx_by_cat, _sizes, unit_groups = _build_uniprot_category_units(cats_ser, up_ser)
    arr = values.reindex(cats_ser.index).to_numpy(dtype=float) if isinstance(values, (pd.DataFrame, pd.Series)) else np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_u, ns = len(unit_groups), arr.shape[1]
    u_arr = np.full((n_u, ns), np.nan, dtype=float)
    with np.errstate(invalid='ignore'):
        for ui, rows_u in enumerate(unit_groups):
            u_arr[ui] = np.nanmean(arr[rows_u], axis=0)
    return u_arr, unit_idx_by_cat, unit_groups


def pgym_category_means(
    values: pd.Series,
    categories: pd.Series,
    uniprots: pd.Series | None = None,
) -> dict[str, float]:
    """Compute official ProteinGym category means and equal-category macro-average ``PG avg``.

    Follows ProteinGym ``performance_DMS_benchmarks.py``:
      1. Average assays sharing the same ``(UniProt_ID, Selection Type)``.
      2. Average unique ``(UniProt_ID, Selection Type)`` units within each of the 5 categories.
      3. Average equally across the 5 category means (``PG avg``).
    """
    u_arr, unit_idx_by_cat, _ = collapse_by_uniprot_category(values, categories, uniprots)
    u_vals = u_arr[:, 0]
    out: dict[str, float] = {}
    with np.errstate(invalid='ignore'):
        for c in PG_CATEGORIES_ALPHA:
            idx = unit_idx_by_cat[c]
            out[c] = float(np.nanmean(u_vals[idx])) if len(idx) and np.isfinite(u_vals[idx]).any() else np.nan
        valid_cats = [out[c] for c in PG_CATEGORIES_ALPHA if np.isfinite(out[c])]
        out['PG avg'] = float(np.mean(valid_cats)) if valid_cats else np.nan
    return out


def boot_pgym_categories(
    per_seed_by_model: dict[str, pd.DataFrame | pd.Series],
    categories: pd.Series,
    B: int = 1000,
    seed: int = 2,
    columns: tuple[str, ...] = (*PG_CATEGORIES_ALPHA, 'PG avg', 'DMS mean'),
    uniprots: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Joint ``[category-stratified (UniProt_ID, Selection Type) × replicate-seed]`` ProteinGym bootstrap.

    Matches the official ProteinGym benchmark aggregation (``performance_DMS_benchmarks.py``):
      1. Within each seed, assays sharing ``(UniProt_ID, Selection Type)`` are averaged first.
      2. Each of the 5 ``PG_CATEGORIES_ALPHA`` categories averages its unique ``(UniProt_ID, category)``
         units and resamples those units with replacement (matching
         ``compute_bootstrap_standard_error_functional_categories``), jointly with replicate-seed
         weights ``multinomial(ns, [1/ns]*ns)`` shared across models and categories on each draw ``b``.
      3. ``PG avg`` is the equal-weighted mean of the 5 category means; ``DMS mean`` is the flat
         unweighted mean across all scored DMS assays (cluster-bootstrapped by ``(UniProt_ID, category)``).
    Returns ``(summary_df, reps_by_model_and_col)``.
    """
    cats_ser = categories.astype(str)
    up_ser = resolve_uniprots(cats_ser.index, uniprots)
    cat_assay_indices = {c: np.flatnonzero((cats_ser == c).to_numpy()) for c in PG_CATEGORIES_ALPHA}
    unit_idx_by_cat, _unit_sizes, unit_groups = _build_uniprot_category_units(cats_ser, up_ser)
    n_units_total = len(unit_groups)
    rng = np.random.default_rng(seed)

    # Pre-draw stratified (UniProt_ID, category) unit indices per category: shape (B, n_units_cat)
    unit_picks = {
        c: rng.integers(0, len(idx), size=(B, len(idx))) if len(idx) else np.zeros((B, 0), dtype=int)
        for c, idx in unit_idx_by_cat.items()
    }
    # Pre-draw independent per-architecture seed weights (shared within the same architecture family)
    from .stats import model_family_for_seed_pairing, seed_weights_for_family

    rows = []
    reps_out: dict[str, dict[str, np.ndarray]] = {}
    for m, raw in per_seed_by_model.items():
        arr = raw.reindex(cats_ser.index).to_numpy(dtype=float) if isinstance(raw, (pd.DataFrame, pd.Series)) else np.asarray(raw, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        ns = arr.shape[1]
        sw = seed_weights_for_family(model_family_for_seed_pairing(m), ns, B, base_seed=seed)  # (B, ns)

        with np.errstate(invalid='ignore'):
            assay_mean = np.nanmean(arr, axis=1)

        # Collapse assays -> (UniProt_ID, category) units per seed: shape (n_units_total, ns)
        u_arr = np.full((n_units_total, ns), np.nan, dtype=float)
        u_scored_assays = np.zeros(n_units_total, dtype=float)
        with np.errstate(invalid='ignore'):
            for ui, rows_u in enumerate(unit_groups):
                u_arr[ui] = np.nanmean(arr[rows_u], axis=0)
                u_scored_assays[ui] = float(np.isfinite(assay_mean[rows_u]).sum())
            u_mean = np.nanmean(u_arr, axis=1)

        fin_u = np.isfinite(u_arr)
        u_zero = np.where(fin_u, u_arr, 0.0)
        # Per draw b, unit u: seed-resampled value (B, n_units_total)
        num_all = np.einsum('bs,us->bu', sw, u_zero)
        den_all = np.einsum('bs,us->bu', sw, fin_u.astype(float))
        with np.errstate(invalid='ignore', divide='ignore'):
            draw_unit_vals = np.where(den_all > 0, num_all / den_all, np.nan)

        pt_col = {}
        rp_col = {}
        cat_assay_counts = {}
        cat_unit_counts = {}
        dms_num_b = np.zeros(B, dtype=float)
        dms_den_b = np.zeros(B, dtype=float)
        for c in PG_CATEGORIES_ALPHA:
            a_idx = cat_assay_indices[c]
            u_idx = unit_idx_by_cat[c]
            cat_assay_counts[c] = int(np.isfinite(assay_mean[a_idx]).sum())
            vals_u = u_mean[u_idx]
            cat_unit_counts[c] = int(np.isfinite(vals_u).sum())
            pt_col[c] = float(np.nanmean(vals_u)) if cat_unit_counts[c] else np.nan
            if len(u_idx):
                picked = np.take_along_axis(draw_unit_vals[:, u_idx], unit_picks[c], axis=1)
                with np.errstate(invalid='ignore'):
                    rp_col[c] = np.nanmean(picked, axis=1)
                # Cluster-weighted contribution to flat DMS mean
                w_pick = u_scored_assays[u_idx][unit_picks[c]] * np.isfinite(picked).astype(float)
                dms_num_b += np.sum(np.where(np.isfinite(picked), picked, 0.0) * w_pick, axis=1)
                dms_den_b += np.sum(w_pick, axis=1)
            else:
                rp_col[c] = np.full(B, np.nan)

        pt_col['PG avg'] = float(np.mean([pt_col[c] for c in PG_CATEGORIES_ALPHA]))
        rp_col['PG avg'] = np.mean([rp_col[c] for c in PG_CATEGORIES_ALPHA], axis=0)
        tot_n = sum(cat_assay_counts.values())
        tot_u = sum(cat_unit_counts.values())
        pt_col['DMS mean'] = float(np.nanmean(assay_mean)) if tot_n else np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            rp_col['DMS mean'] = np.where(dms_den_b > 0, dms_num_b / dms_den_b, np.nan)
        reps_out[m] = rp_col

        seed_rhos_pg_avg = []
        if ns > 1:
            for s_idx in range(ns):
                c_means = [np.nanmean(u_arr[unit_idx_by_cat[c], s_idx]) for c in PG_CATEGORIES_ALPHA if len(unit_idx_by_cat[c])]
                seed_rhos_pg_avg.append(float(np.mean(c_means)))
        pg_seed_sd = seed_sd(seed_rhos_pg_avg)

        for col in columns:
            lo, hi = ci(rp_col[col])
            n_dms = cat_assay_counts[col] if col in cat_assay_counts else tot_n
            n_u_col = cat_unit_counts[col] if col in cat_unit_counts else tot_u
            rows.append(dict(
                model=m,
                column=col,
                value=pt_col[col],
                lo=lo,
                hi=hi,
                n_dms=n_dms,
                n_units=n_u_col,
                n_seeds=ns,
                seed_sd_pg_avg=pg_seed_sd if col == 'PG avg' else np.nan,
            ))
    return pd.DataFrame(rows), reps_out


def sigma_delta_pvalues(
    df: pd.DataFrame,
    per_seed_dep: dict[tuple[str, float], pd.DataFrame] | None = None,
    B: int = 20000,
    seed: int = 3,
) -> pd.DataFrame:
    """Compute category × sigma (0.5, 1.0) paired ``Delta rho`` vs ``sigma = 0`` with Bonferroni adjustment.

    Follows the official ProteinGym hierarchy by collapsing assays sharing ``(UniProt_ID, category)``
    first and resampling unique ``(UniProt_ID, category)`` units jointly with replicate seeds.
    """
    rng = np.random.default_rng(seed)
    rows = []
    has_up = 'uniprot' in df.columns
    for cat in PG_CATEGORIES:
        g = df[df['category'] == cat]
        assays = list(g['assay'])
        n_a = len(assays)
        if n_a == 0:
            continue
        up_ser = g['uniprot'].astype(str) if has_up else resolve_uniprots(pd.Index(assays))
        up_vals = up_ser.to_numpy(dtype=str)
        uniq_ups = sorted(set(up_vals))
        n_u = len(uniq_ups)
        u_groups = [np.flatnonzero(up_vals == u) for u in uniq_ups]
        picks = rng.integers(0, n_u, size=(B, n_u))
        for sg in [s for s in SIGMAS if s > 0.0]:
            d_assay = (g[f'rho_dep_{sg}'] - g['rho_dep_0.0']).to_numpy(dtype=float)
            with np.errstate(invalid='ignore'):
                d_pt = np.array([
                    float(np.nanmean(d_assay[idx])) if np.isfinite(d_assay[idx]).any() else np.nan
                    for idx in u_groups
                ], dtype=float)
            fin_u = np.isfinite(d_pt)
            if not fin_u.any():
                continue
            if per_seed_dep is not None and ('deployed', sg) in per_seed_dep and ('deployed', 0.0) in per_seed_dep:
                s_hi_a = per_seed_dep[('deployed', sg)].reindex(assays).to_numpy(dtype=float)
                s_0_a = per_seed_dep[('deployed', 0.0)].reindex(assays).to_numpy(dtype=float)[:, :1]
                ns = s_hi_a.shape[1]
                with np.errstate(invalid='ignore'):
                    s_hi = np.vstack([np.nanmean(s_hi_a[idx], axis=0) for idx in u_groups])
                    s_0 = np.vstack([np.nanmean(s_0_a[idx], axis=0) for idx in u_groups])
                sw = rng.multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(float) / ns if ns > 1 else np.ones((B, 1))
                fin = np.isfinite(s_hi)
                num = np.einsum('bs,us->bu', sw, np.where(fin, s_hi, 0.0))
                den = np.einsum('bs,us->bu', sw, fin.astype(float))
                with np.errstate(invalid='ignore', divide='ignore'):
                    hi_draw = np.where(den > 0, num / den, np.nan)
                delta_draw = hi_draw - s_0.T
                with np.errstate(invalid='ignore'):
                    m = np.nanmean(np.take_along_axis(delta_draw, picks, axis=1), axis=1)
            else:
                with np.errstate(invalid='ignore'):
                    m = np.nanmean(d_pt[picks], axis=1)
            p_b = boot_pvalue(m, null=0.0, alternative='two-sided')
            lo, hi = ci(m)
            d_fin = d_pt[fin_u]
            p_w = float(wilcoxon(d_fin).pvalue) if len(d_fin) >= 5 and np.any(d_fin != 0) else np.nan
            rows.append(dict(
                category=cat,
                sigma=sg,
                n_assays=int(np.isfinite(d_assay).sum()),
                n_units=int(fin_u.sum()),
                B=int(B),
                mean_delta=float(np.mean(d_fin)),
                median_delta=float(np.median(d_fin)),
                ci_lo=lo,
                ci_hi=hi,
                share_improved=float((d_fin > 0).mean()),
                p_boot=p_b,
                p_wilcoxon=p_w,
            ))
    R = pd.DataFrame(rows)
    if len(R):
        # Step-down Holm-Bonferroni (and Bonferroni) across the m = 5 categories per fixed sigma
        for col_out in ('p_holm', 'p_wilcoxon_holm', 'p_bonf', 'p_wilcoxon_bonf'):
            R[col_out] = np.nan
        for _sg, idx_g in R.groupby('sigma', sort=False).groups.items():
            R.loc[idx_g, 'p_holm'] = holm(R.loc[idx_g, 'p_boot'])
            R.loc[idx_g, 'p_wilcoxon_holm'] = holm(R.loc[idx_g, 'p_wilcoxon'])
            R.loc[idx_g, 'p_bonf'] = bonferroni(R.loc[idx_g, 'p_boot'])
            R.loc[idx_g, 'p_wilcoxon_bonf'] = bonferroni(R.loc[idx_g, 'p_wilcoxon'])
    return R


def draw_property_sigma_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    pval_df: pd.DataFrame,
    mark_leaks: bool = False,
    stats_without_leaks: bool = False,
    compact: bool = False,
    p_stars: bool = False,
    two_line_headers: bool = False,
    short_sigma_ticks: bool = False,
    show_medians: bool = True,
    bracket_uniform_stars: bool = False,
    use_holm: bool = True,
    include_zero: bool = True,
) -> None:
    """Draw the paired ``sigma`` sweep box/trajectory panel onto ``ax`` without mutating global rcParams."""
    from . import style

    rng = np.random.default_rng(1)
    sigs_plot = [s for s in SIGMAS if (include_zero and s == 0.0) or (s != 0.0 and f'rho_dep_{s}' in df.columns)]
    n_s = len(sigs_plot)
    dense = n_s >= 4
    if compact:
        gap = 0.85 if dense else 0.7
        w = 0.70 if dense else 0.8
        f_mean = 4.6 if dense else 6.4
        f_head = 7.4
        f_tick = 4.8 if dense else 6.0
        ms = 2.0 if dense else 2.5
    else:
        gap = 0.46 if (dense and short_sigma_ticks) else (0.72 if dense else 0.78)
        w = 0.74 if (dense and short_sigma_ticks) else (0.76 if dense else 0.82)
        f_mean = 7.2 if dense else 8.0
        f_head = 10.5
        f_tick = 6.6 if (dense and short_sigma_ticks) else (8.2 if dense else 8.5)
        ms = 2.8 if dense else 3.2
    ms_ex = 1.15 * ms
    excluded_col = '#9a9a96'

    pos, spans, x = {}, {}, 0.0
    for cat in PG_CATEGORIES:
        for k in range(n_s):
            pos[(cat, k)] = x
            x += 1.0
        spans[cat] = (pos[(cat, 0)], pos[(cat, n_s - 1)])
        x += gap

    ax.grid(axis='y', color=style.GRID, lw=0.7)
    ax.grid(axis='x', visible=False)
    ax.set_axisbelow(True)

    for i, cat in enumerate(PG_CATEGORIES):
        x0, x1 = spans[cat]
        if i % 2 == 0:
            ax.axvspan(x0 - 0.5 - gap / 2, x1 + 0.5 + gap / 2, color=style.BAND, lw=0, zorder=0)
        g = df[df['category'] == cat]
        if g.empty:
            continue
        col = CATEGORY_COLOR[cat]
        cols_y = []
        for sg in sigs_plot:
            if sg == 0.0:
                cols_y.append(np.zeros(len(g), dtype=float))
            else:
                d_col = f'd_{sg}'
                cols_y.append((g[d_col] if d_col in g else (g[f'rho_dep_{sg}'] - g['rho_dep_0.0'])).to_numpy(dtype=float))
        Y = np.column_stack(cols_y)
        jit = (rng.random(len(g)) - 0.5) * (w * 0.56)
        leaked = g['leaked'].astype(bool).to_numpy() if 'leaked' in g else np.zeros(len(g), dtype=bool)
        lk = leaked if mark_leaks else np.zeros(len(g), dtype=bool)
        use = ~leaked if stats_without_leaks else np.ones(len(g), dtype=bool)
        dot = style.vivid(col) if mark_leaks else col

        for r_idx, y in enumerate(Y):
            xs_r = np.array([pos[(cat, k)] + jit[r_idx] for k in range(n_s)], dtype=float)
            ok_r = np.isfinite(y)
            if ok_r.sum() >= 2:
                ax.plot(
                    xs_r[ok_r],
                    y[ok_r],
                    color=excluded_col if lk[r_idx] else dot,
                    alpha=0.55 if lk[r_idx] else 0.18,
                    lw=0.4 if lk[r_idx] else 0.55,
                    zorder=2 if lk[r_idx] else 2.2,
                )
        r_cat_p = pval_df[pval_df['category'] == cat].set_index('sigma') if len(pval_df) else pd.DataFrame()
        for k, sg_k in enumerate(sigs_plot):
            c = pos[(cat, k)]
            y = Y[:, k]
            fin_k = np.isfinite(y)
            use_k = use & fin_k
            if sg_k != 0.0 and use_k.any():
                q1, med, q3 = np.quantile(y[use_k], [0.25, 0.5, 0.75])
                mean_k = float(r_cat_p.loc[sg_k, 'mean_delta']) if (sg_k in r_cat_p.index and 'mean_delta' in r_cat_p.columns) else float(y[use_k].mean())
                ax.add_patch(plt.Rectangle((c - w / 2, q1), w, q3 - q1, fc=col, alpha=0.22, ec='none', zorder=1))
                ax.plot([c - w / 2, c + w / 2], [mean_k] * 2, color=style.darken(col), lw=0.9, zorder=4, solid_capstyle='butt')
            if (lk & fin_k).any():
                ax.plot((c + jit)[lk & fin_k], y[lk & fin_k], 'x', ms=ms_ex, color=excluded_col, alpha=0.95, mew=0.5, zorder=2.8)
            if ((~lk) & fin_k).any():
                ax.plot((c + jit)[(~lk) & fin_k], y[(~lk) & fin_k], 'o', ms=ms, color=dot, alpha=0.92 if mark_leaks else 0.8, mew=0, zorder=3.4)
            if use_k.any():
                med = float(np.median(y[use_k]))
                ax.plot([c - w / 2, c + w / 2], [med, med], color='#333333', lw=1.7, zorder=5)
                if sg_k != 0.0 and show_medians:
                    if not compact:
                        # Place median Δρ values cleanly in two staggered sub-rows just inside the bottom x-axis
                        # so adjacent labels stay well separated even at the Nature 5 pt printed floor,
                        # with zero obstruction of the data cloud above.
                        y_ax_lbl = 0.090 if (k % 2 == 1) else 0.014
                        med_txt = f'{med:+.3f}'
                        if short_sigma_ticks and med_txt.startswith(('+0.', '-0.')):
                            med_txt = med_txt[0] + med_txt[2:]
                        ax.text(
                            c, y_ax_lbl, med_txt, transform=ax.get_xaxis_transform(),
                            ha='center', va='bottom', fontsize=f_mean, fontweight='semibold',
                            color='#222222', zorder=8,
                        )
                    else:
                        if dense:
                            if k % 2 == 1:
                                y_lbl, va_lbl = max(med, float(q3)) + 0.016, 'bottom'
                            else:
                                y_lbl, va_lbl = min(med, float(q1)) - 0.016, 'top'
                        else:
                            y_lbl, va_lbl = med + 0.012, 'bottom'
                        ax.text(
                            c, y_lbl, f'{med:+.3f}', ha='center', va=va_lbl,
                            fontsize=f_mean, fontweight='semibold', zorder=8,
                            bbox=dict(fc='white', ec='none', alpha=0.72, pad=0.05),
                        )
        tr = ax.get_xaxis_transform()
        if not compact and show_medians and i == 0:
            ax.text(
                pos[(cat, 0)], 0.014, 'Med.', transform=tr,
                ha='center', va='bottom', fontsize=f_mean, fontweight='bold',
                color='#555555', zorder=8,
            )
        n_txt = f'{int(use.sum())}' + (f' of {len(g)}' if use.sum() < len(g) else '')
        ax.plot([x0 - 0.44, x1 + 0.44], [1.012, 1.012], transform=tr, clip_on=False, color='#444444', lw=1.3)
        hdr = f'{PG_CATEGORY_SHORT[cat]}\n({n_txt})' if (compact or two_line_headers) else f'{PG_CATEGORY_LABEL[cat]} ({n_txt})'
        ax.text((x0 + x1) / 2, 1.022, hdr, transform=tr, ha='center', va='bottom', fontsize=f_head if not two_line_headers else 8.8, fontweight='bold', color='#333333', linespacing=1.05)

    ax.axhline(0, color='#8a8982', lw=1.0, zorder=1)
    xticks, xlabels = [], []
    bracket_cats: list[tuple[str, str]] = []
    B_p = int(pval_df['B'].iloc[0]) if (len(pval_df) and 'B' in pval_df.columns and pd.notna(pval_df['B'].iloc[0])) else None
    for cat in PG_CATEGORIES:
        r_cat = pval_df[pval_df['category'] == cat].set_index('sigma') if len(pval_df) else pd.DataFrame()
        cat_p_strs: list[str] = []
        for k, sg_k in enumerate(sigs_plot):
            if sg_k == 0.0:
                cat_p_strs.append('')
                continue
            if sg_k in r_cat.index:
                p_col = 'p_holm' if (use_holm and 'p_holm' in r_cat.columns) else 'p_boot'
                p_val = float(r_cat.loc[sg_k, p_col])
                if p_stars:
                    if not np.isfinite(p_val):
                        p_str = ''
                    elif p_val < 1e-4:
                        p_str = '****'
                    elif p_val < 1e-3:
                        p_str = '***'
                    elif p_val < 1e-2:
                        p_str = '**'
                    elif p_val < 0.05:
                        p_str = '*'
                    else:
                        p_str = 'ns'
                else:
                    p_str = fmt_p(p_val, B=B_p, prefix='p=' if not dense else '')
                    if dense:
                        p_str = (
                            p_str.replace('< 1.0e-03', '<1e-3')
                            .replace('<1.0e-03', '<1e-3')
                            .replace('< 0.001', '<1e-3')
                            .replace('<0.001', '<1e-3')
                            .replace('< 1.0e-04', '<1e-4')
                            .replace('<1.0e-04', '<1e-4')
                        )
            else:
                p_str = ''
            cat_p_strs.append(p_str)
        nz_stars = [s for sg_k, s in zip(sigs_plot, cat_p_strs) if sg_k != 0.0 and s]
        n_nz = sum(1 for sg_k in sigs_plot if sg_k != 0.0)
        use_bracket = (
            bracket_uniform_stars
            and p_stars
            and len(nz_stars) == n_nz
            and len(set(nz_stars)) == 1
            and nz_stars[0] in ('***', '****')
        )
        if use_bracket:
            bracket_cats.append((cat, nz_stars[0]))
        for k, sg_k in enumerate(sigs_plot):
            xticks.append(pos[(cat, k)])
            if sg_k == 0.0:
                xlabels.append('0')
            else:
                if short_sigma_ticks:
                    s_lbl = {0.25: '.25', 0.5: '.5', 0.75: '.75', 1.0: '1'}.get(float(sg_k), f'{sg_k:g}')
                else:
                    s_lbl = f'{sg_k:.1f}' if sg_k in (0.5, 1.0) else f'{sg_k:g}'
                p_str = '' if use_bracket else cat_p_strs[k]
                xlabels.append(f'{s_lbl}\n{p_str}'.rstrip())
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=f_tick)
    ax.set_xlim(-0.56 if short_sigma_ticks else -0.8, x - gap - (0.44 if short_sigma_ticks else 0.2))
    if bracket_cats:
        tr_b = ax.get_xaxis_transform()
        yb = -0.080
        bh = 0.014
        first_nz = next((idx for idx, s in enumerate(sigs_plot) if s != 0.0), 0)
        for cat_b, star_b in bracket_cats:
            bx0 = pos[(cat_b, first_nz)] - 0.26
            bx1 = pos[(cat_b, len(sigs_plot) - 1)] + 0.26
            ax.plot(
                [bx0, bx0, bx1, bx1], [yb + bh, yb, yb, yb + bh],
                transform=tr_b, color='#333333', lw=1.0, solid_capstyle='butt', clip_on=False, zorder=8,
            )
            ax.text(
                (bx0 + bx1) / 2, yb - 0.006, star_b,
                transform=tr_b, ha='center', va='top', fontsize=f_tick, color='#000000', clip_on=False, zorder=8,
            )
    lbl_fs = 10.2 if not compact else 9.0
    if p_stars and short_sigma_ticks:
        adj_s = 'Holm per σ: ' if use_holm else ''
        xlbl = f'σ (LoRA scale; {adj_s}* p<0.05, ** <1e-2, *** <1e-3, ns ≥0.05)'
    elif p_stars:
        adj_s = 'Holm per σ: ' if use_holm else ''
        xlbl = f'σ (LoRA scale; {adj_s}* p<0.05, ** p<1e-2, *** p<1e-3, ns p≥0.05)'
    elif dense:
        xlbl = 'σ (LoRA scale; two-sided p below each σ)'
    else:
        xlbl = 'σ (LoRA scale)'
    ax.set_xlabel(xlbl, fontsize=lbl_fs, labelpad=12 if bracket_cats else 4)
    ax.set_ylabel('Δρ versus ESM3-small-open', fontsize=lbl_fs)
    if not compact:
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(min(ylo, -0.535), yhi)
        ax.tick_params(axis='y', labelsize=9.2)
