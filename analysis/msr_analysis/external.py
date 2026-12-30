"""Unified model selection (all seeds) and mutation-level bootstrap helpers for external benchmarks."""
from __future__ import annotations

import pickle
from types import MappingProxyType

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import models as R
from .boot import bootstrap_rho, ci
from .data import Frame, load_frame
from .paths import CACHE, TASKS, atomic_pickle_dump
from .registry import DMS3, EXT13, MODELS

EXT_ORDER = list(R.UNIFIED)
EXT_MODELS = MappingProxyType({m.name: MODELS[m.name] for m in R.ROSTER})

# Canonical 12 experimental ΔΔG external sets matching Main Fig. 3d (excludes S571 ΔTm in °C)
EXT12_DDG: tuple[str, ...] = (
    'ssym', 's461', 'k2369', 'k3822', 's783', 's2648',
    'q3421', 's8754', 's669', 'ptmul', 'ptmuld', 'm1261',
)
# Single-mutant subset of EXT12_DDG (PTMUL, PTMUL-D, and M1261 contain zero single mutants)
EXT_DDG_SINGLES: tuple[str, ...] = (
    'ssym', 's461', 'k2369', 'k3822', 's783', 's2648', 'q3421', 's8754', 's669',
)


def canonical_thermo_id(codes: np.ndarray, muts: np.ndarray) -> np.ndarray:
    """Canonical ``(PDB, sorted-mutation)`` chain-agnostic deduplication key across experimental ΔΔG datasets (10,123-variant pool)."""
    out = []
    for c, m in zip(codes, muts):
        ms = str(m)
        cm = ':'.join(sorted(ms.split(':'))) if ':' in ms else ms
        out.append(f'{str(c).upper()}_{cm}')
    return np.asarray(out, dtype=object)


def load_dedup_ext12_ddg(
    model_specs: list[tuple[str, str, str, str, str]],
    *,
    singles_only: bool = False,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build the canonical mean-deduplicated ``EXT12_DDG`` pool (matching Main Fig. 3d), preserving per-seed arrays.

    Args:
        model_specs: Sequence of ``(single_key, multi_key, label, color, group)`` tuples.
            Supports special keys ``'__esmc_msr__'`` and ``'__zero__'``.
        singles_only: If ``True``, restricts to the exact single-mutant subset of ``EXT12_DDG``
            (``EXT_DDG_SINGLES``, ``N = 8,652`` unique singles across ``429`` clusters).

    Returns:
        ``(meta_df, preds_by_label)`` where ``meta_df`` carries
        ``['cid', 'cluster', 'code', 'ds_first', 'row_id_first', 'n_mut', 'seq_len', 'y']``
        and ``preds_by_label[label]`` has shape ``(n_seeds, N)``.
    """
    from scripts._si_esm3_loaders import ESMC_MSR_NAME, load_model_on_frame

    datasets = EXT_DDG_SINGLES if singles_only else EXT12_DDG
    meta_parts: list[pd.DataFrame] = []
    pred_parts: dict[str, list[np.ndarray]] = {lbl: [] for _sk, _mk, lbl, _c, _g in model_specs}
    n_seeds_map: dict[str, int] = {}

    for ds in datasets:
        fr = load_frame(ds)
        sp = fr.spine
        use = sp['use'].to_numpy(bool) & np.isfinite(sp['y'].to_numpy(float))
        nm = sp['n_mut'].to_numpy(int)
        if singles_only:
            use &= (nm == 1)
        if not use.any():
            continue
        cid = canonical_thermo_id(sp['code'].to_numpy()[use], sp['mut'].to_numpy()[use])
        meta_parts.append(pd.DataFrame({
            'cid': cid,
            'cluster': sp['cluster'].astype(str).to_numpy()[use],
            'code': sp['code'].astype(str).to_numpy()[use],
            'ds_first': np.full(int(use.sum()), ds, dtype=object),
            'row_id_first': sp['row_id'].to_numpy()[use],
            'n_mut': nm[use],
            'seq_len': sp['seq_len'].to_numpy(float)[use],
            'y': sp['y'].to_numpy(float)[use],
        }))

        for s_key, m_key, lbl, _col, _grp in model_specs:
            if s_key == '__esmc_msr__':
                esmc_d = load_model_on_frame(fr, ds, ESMC_MSR_NAME)
                sub_k = 'wt' if singles_only else 'dep'
                if esmc_d is None or sub_k not in esmc_d:
                    raise KeyError(f'Missing ESMC-600M-MSR ({sub_k}) on dataset {ds}')
                arr = np.atleast_2d(esmc_d[sub_k])[:, use]
            elif s_key == '__zero__':
                arr = np.zeros((1, int(use.sum())), dtype=float)
            elif s_key == 'tmpnn' and m_key == 'tmpnnd':
                if 'tmpnn' not in fr.preds:
                    raise KeyError(f'Missing tmpnn on dataset {ds}')
                ps = np.atleast_2d(fr.preds['tmpnn'])
                pm = np.atleast_2d(fr.preds['tmpnnd']) if ('tmpnnd' in fr.preds and not singles_only) else None
                if pm is None:
                    arr = ps[:, use]
                else:
                    ns = min(ps.shape[0], pm.shape[0])
                    arr = np.where((nm == 2)[None, :], pm[:ns], ps[:ns])[:, use]
            elif s_key == m_key or singles_only:
                if s_key not in fr.preds:
                    raise KeyError(f'Missing {s_key} on dataset {ds}')
                arr = np.atleast_2d(fr.preds[s_key])[:, use]
            else:
                ps = np.atleast_2d(fr.preds[s_key]) if s_key in fr.preds else None
                pm = np.atleast_2d(fr.preds[m_key]) if m_key in fr.preds else None
                if ps is None and pm is None:
                    raise KeyError(f'Missing {s_key}/{m_key} on dataset {ds}')
                if pm is None:
                    arr = ps[:, use]
                elif ps is None:
                    arr = pm[:, use]
                else:
                    ns = min(ps.shape[0], pm.shape[0])
                    arr = np.where((nm == 1)[None, :], ps[:ns], pm[:ns])[:, use]

            if lbl in n_seeds_map:
                ns_min = min(n_seeds_map[lbl], arr.shape[0])
                n_seeds_map[lbl] = ns_min
                pred_parts[lbl] = [p[:ns_min] for p in pred_parts[lbl]] + [arr[:ns_min]]
            else:
                n_seeds_map[lbl] = arr.shape[0]
                pred_parts[lbl].append(arr)

    meta = pd.concat(meta_parts, ignore_index=True)
    col_dict: dict[str, np.ndarray] = {}
    agg_spec: dict[str, tuple[str, str]] = {
        'cluster': ('cluster', 'first'),
        'code': ('code', 'first'),
        'ds_first': ('ds_first', 'first'),
        'row_id_first': ('row_id_first', 'first'),
        'n_mut': ('n_mut', 'first'),
        'seq_len': ('seq_len', 'mean'),
        'y': ('y', 'mean'),
    }
    for _sk, _mk, lbl, _col, _grp in model_specs:
        cat_m = np.concatenate(pred_parts[lbl], axis=1)
        for s in range(cat_m.shape[0]):
            cn = f'__m__{lbl}__s{s}'
            col_dict[cn] = cat_m[s]
            agg_spec[cn] = (cn, 'mean')

    full = pd.concat([meta, pd.DataFrame(col_dict)], axis=1)
    dedup = full.groupby('cid', sort=False).agg(**agg_spec).reset_index()
    preds_out = {
        lbl: np.vstack([dedup[f'__m__{lbl}__s{s}'].to_numpy(float) for s in range(n_seeds_map[lbl])])
        for _sk, _mk, lbl, _col, _grp in model_specs
    }
    return dedup[['cid', 'cluster', 'code', 'ds_first', 'row_id_first', 'n_mut', 'seq_len', 'y']], preds_out

_CACHE_VERSION = 8


def register_ext_styles() -> None:
    """No-op kept for backwards compatibility: ``registry.MODELS`` already includes all canonical roster names."""
    return None


def model_key_for_dataset(model_name: str, fr: Frame) -> str | None:
    """Return the prediction key in ``fr.preds`` appropriate for ``model_name`` on dataset ``fr``."""
    sp = fr.spine[fr.spine['use']]
    is_multi = bool((sp['n_mut'] > 1).any())
    has_higher = bool((sp['n_mut'] > 2).any())
    m = R.BY_NAME[model_name]
    if model_name == 'ThermoMPNN':
        key = ('tmpnn' if has_higher else 'tmpnnd') if is_multi else 'tmpnn'
    elif model_name == 'ProSST':
        # Canonical ProSST WT-view additive readout on all non-epistasis benchmarks
        key = m.single
    else:
        key = m.multi if is_multi else m.single
    return key if key in fr.preds else None


def seed_frame(ds: str, fr: Frame, models=None) -> tuple[Frame, dict[str, str]]:
    """Return ``(Frame keyed by roster model names, {model_name: raw_key})``."""
    preds = {}
    used = {}
    for m in (EXT_ORDER if models is None else models):
        k = model_key_for_dataset(m, fr)
        if k is not None:
            preds[m] = fr.preds[k]
            used[m] = k
    return Frame(ds, fr.spine, preds), used


def load_mutation_boot(refresh: bool = False) -> dict:
    """Compute (or load cached) mutation-level bootstrap intervals across ``EXT13``, ``DMS3``, and ``domainome``."""
    cache_path = CACHE / 'boot_ext_mutation.pkl'
    if cache_path.exists() and not refresh:
        with open(cache_path, 'rb') as fh:
            cached = pickle.load(fh)
        if isinstance(cached, dict) and cached.get('version') == _CACHE_VERSION:
            return cached

    point_out = {}
    reps_out = {}
    keys_out = {}

    def _run_group(frames, keys, kind, B, seed, per_protein):
        pt, rp = bootstrap_rho(frames, keys, kind=kind, B=B, seed=seed, per_protein=per_protein)
        for ds, kmap in pt.items():
            reps_out[ds] = {}
            for m, (r, _ps, _n, _ng) in kmap.items():
                lo, hi = ci(rp[ds][m])
                point_out[(ds, m)] = (r, lo, hi)
                reps_out[ds][m] = rp[ds][m]

    ext_frames = {}
    for ds in EXT13:
        fr, used = seed_frame(ds, load_frame(ds))
        ext_frames[ds] = fr
        for m, rk in used.items():
            keys_out[(ds, m)] = rk
    ext_keys = sorted({m for fr in ext_frames.values() for m in fr.preds})
    _run_group(ext_frames, ext_keys, kind='mutation', B=1000, seed=11, per_protein=False)

    for i, ds in enumerate(DMS3):
        if not (TASKS / f'{ds}.csv.gz').exists():
            continue
        fr, used = seed_frame(ds, load_frame(ds))
        for m, rk in used.items():
            keys_out[(ds, m)] = rk
        _run_group({ds: fr}, list(fr.preds), kind='mutation', B=1000, seed=12 + i, per_protein=False)

    dom_fr, dom_used = seed_frame('domainome', load_frame('domainome'))
    for m, rk in dom_used.items():
        keys_out[('domainome', m)] = rk
    _run_group({'domainome': dom_fr}, list(dom_fr.preds), kind='mutation', B=1000, seed=30, per_protein=True)

    payload = dict(version=_CACHE_VERSION, point=point_out, reps=reps_out, keys=keys_out)
    atomic_pickle_dump(payload, cache_path)
    return payload


def point_rho(fr: Frame, key: str) -> tuple[float, int]:
    """Return ``(seed_mean_pooled_rho, n_rows)`` for ``key`` on ``fr``."""
    sp = fr.spine
    y = sp['y'].to_numpy()
    rho, n = [], 0
    for pr in np.atleast_2d(fr.preds[key]):
        ok = (sp['use'] & np.isfinite(sp['y'])).to_numpy() & np.isfinite(pr)
        rho.append(float(spearmanr(pr[ok], y[ok])[0]))
        n = int(ok.sum())
    return float(np.mean(rho)), n


def fresh_frames(S: pd.DataFrame, tol: float = 5e-4) -> dict[str, Frame]:
    """Verify ``{dataset: Frame}`` reproduces ``S`` (columns ``dataset, key, rho``), refreshing once if stale."""
    out = {}
    for attempt in (0, 1):
        bad = []
        for ds in sorted(S.dataset.unique()):
            if attempt:
                load_frame(ds, refresh=True)
            out[ds] = load_frame(ds)
            bad += [
                (ds, r.key, round(point_rho(out[ds], r.key)[0], 4), round(r.rho, 4))
                for r in S[S.dataset == ds].itertuples()
                if abs(point_rho(out[ds], r.key)[0] - r.rho) > tol
            ]
        if not bad:
            return out
        print(('frame cache disagrees with figure data for %d cells, rebuilding: ' % len(bad)) if not attempt else 'STILL DISAGREES:', bad[:6], flush=True)
    raise SystemExit('frames do not reproduce thermostability_rho.csv: rerun 02_thermostability.py --refresh first')
