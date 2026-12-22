"""Shared epistasis-hierarchy table builder, domain-cloning 3-seed bootstrapper, and saturation smoother.

Wraps ``esm_msr.epi_metrics`` so ``11d``, ``11n``, ``98``, ``12``, and MGnify epistasis analyses share one
implementation without cross-script ``importlib`` hacks.
"""
from __future__ import annotations

import copy
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

from esm_msr import epi_metrics as E

from .boot import ci
from .stats import model_family_for_seed_pairing, seed_sd, seed_weights_for_family
from .structures import parse_mutations

EPI_BASE_METRICS = ('naive_rho', 'beyond_rho', 'line_rho', 'cell_rank', 'cell_mag')
EPI_EXTENDED_METRICS = (
    'naive_rho', 'beyond_rho', 'line_rho', 'cell_rank', 'cell_mag', 'cell_mag_pooled', 'cell_mag_gt0',
    'naive_rho_gt1', 'beyond_rho_gt1', 'line_rho_gt1', 'cell_rank_gt1', 'cell_mag_gt1', 'cell_mag_pooled_gt1',
    'naive_rho_sub0', 'beyond_rho_sub0', 'line_rho_sub0', 'cell_rank_sub0', 'cell_mag_sub0', 'cell_mag_pooled_sub0',
)
PER_DOMAIN_MAX_BINS = 15
PER_DOMAIN_MIN_BIN_N = 25


def parse_mut_key(mut_str: str, code: str) -> tuple[tuple[str, int, str], ...] | None:
    """Parse ``mut_str`` on ``code`` into ``((code, pos, mut_aa), ...)`` as expected by ``esm_msr.epi_metrics.Table``."""
    toks = parse_mutations(mut_str, sep=':')
    if not toks:
        return None
    return tuple((str(code), pos, mut_aa) for _wt, pos, mut_aa in toks)


def smooth_on(x, v, nbins: int = E.SMOOTH_BINS) -> np.ndarray:
    """Piecewise-linear quantile-bin conditional expectation ``E[v | x]`` (delegating to ``esm_msr.epi_metrics.smooth_on``)."""
    return E.smooth_on(np.asarray(x, dtype=float), np.asarray(v, dtype=float), nbins=nbins)


def make_epi_table(
    spine: pd.DataFrame,
    wt,
    mt,
    comb=None,
    heads: tuple[str, ...] = ('epi', 'add'),
    wt_rev=None,
    link=None,
    mask=None,
) -> E.Table:
    """Construct an ``esm_msr.epi_metrics.Table`` from a ``Frame.spine`` and 1D per-row predictions."""
    use = spine['use'].to_numpy(dtype=bool) if 'use' in spine else np.ones(len(spine), dtype=bool)
    if mask is not None:
        use = use & np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(use)
    code_col = 'code' if 'code' in spine else 'code_wt'
    mut_col = 'mut' if 'mut' in spine else 'mut_type'
    ddg_col = 'y' if 'y' in spine else 'ddG_ML'
    code = spine[code_col].astype(str).to_numpy()[idx]
    mut = spine[mut_col].astype(str).to_numpy()[idx]
    keys = [parse_mut_key(m, c) for m, c in zip(mut, code)]
    st = np.array(['single' if k and len(k) == 1 else ('double' if k and len(k) == 2 else 'other') for k in keys], dtype=object)
    wt_arr = np.asarray(wt, dtype=float)[idx]
    mt_arr = np.asarray(mt, dtype=float)[idx]
    comb_arr = mt_arr if comb is None else np.asarray(comb, dtype=float)[idx]
    items = dict(
        mut_key=keys,
        subset_type=st,
        ddG=spine[ddg_col].to_numpy(dtype=float)[idx],
        dddG=spine['dddG_ML'].to_numpy(dtype=float)[idx],
        dG_wt=spine['dG_wt'].to_numpy(dtype=float)[idx],
        wt=wt_arr,
        mt=mt_arr,
        comb=comb_arr,
    )
    if wt_rev is not None:
        items['wt_rev'] = np.asarray(wt_rev, dtype=float)[idx]
    return E.Table(items, link, heads=heads)


def subset_epi_table(table: E.Table, mask) -> E.Table:
    """Return a shallow-sliced ``E.Table`` restricted to double rows matching ``mask`` (length ``table.n``)."""
    r = copy.copy(table)
    idx = np.flatnonzero(mask)
    n0 = table.n
    for name, v in vars(table).items():
        if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n0:
            setattr(r, name, v[idx])
        elif isinstance(v, dict):
            setattr(r, name, {k: (a[idx] if isinstance(a, np.ndarray) and a.ndim == 1 and len(a) == n0 else a) for k, a in v.items()})
    r.n = len(idx)
    r._mats = None
    return r


def resample_epi_table(table: E.Table, idx: np.ndarray, rep: np.ndarray) -> E.Table:
    """Clone resampled domains cleanly by offsetting ``pair``, ``row``, ``col``, and ``lib`` per domain copy ``rep``."""
    r = copy.copy(table)
    n0 = table.n
    for name, v in vars(table).items():
        if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n0:
            setattr(r, name, v[idx])
        elif isinstance(v, dict):
            setattr(r, name, {k: (a[idx] if isinstance(a, np.ndarray) and a.ndim == 1 and len(a) == n0 else a) for k, a in v.items()})
    r.n = len(idx)
    if len(idx):
        r.pair = table.pair[idx] + rep * (int(table.pair.max()) + 1)
        rc_span = int(max(table.row.max(), table.col.max())) + 1
        r.row = table.row[idx] + rep * rc_span
        r.col = table.col[idx] + rep * rc_span
        r.lib = table.lib[idx] + rep * (int(table.lib.max()) + 1)
    r._mats = None
    return r


def _dc_nan_mask(ok: np.ndarray, min_line: int = 3) -> np.ndarray:
    """Iteratively prune rows and columns with fewer than ``min_line`` valid cells."""
    mask = np.asarray(ok, dtype=bool).copy()
    while True:
        ru, cu = mask.sum(1), mask.sum(0)
        bad_r = (ru > 0) & (ru < min_line)
        bad_c = (cu > 0) & (cu < min_line)
        if not bad_r.any() and not bad_c.any():
            break
        mask[bad_r, :] = False
        mask[:, bad_c] = False
    return mask


def _dc_nan(M: np.ndarray, min_line: int = 3, n_iter: int = 8) -> np.ndarray:
    """NaN-aware iterative double-centering after pruning rows/columns with ``< min_line`` cells."""
    mask = _dc_nan_mask(np.isfinite(M), min_line=min_line)
    out = np.full(M.shape, np.nan, dtype=float)
    r_nz = mask.sum(1) > 0
    c_nz = mask.sum(0) > 0
    if not r_nz.any() or not c_nz.any():
        return out
    sub_m = mask[np.ix_(r_nz, c_nz)]
    X = np.where(sub_m, M[np.ix_(r_nz, c_nz)], np.nan).astype(float, copy=False)
    for _ in range(n_iter):
        X = X - np.nanmean(X, axis=1, keepdims=True)
        X = X - np.nanmean(X, axis=0, keepdims=True)
    out[np.ix_(r_nz, c_nz)] = X
    return out


def _cell_mag_dc_nan(
    table: E.Table,
    head: str,
    rm: np.ndarray | None = None,
    rp: np.ndarray | None = None,
    row_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute ``(per_matrix_mean_rho, pooled_rho)`` via unified NaN-aware double-centering (``_dc_nan``) on unsmoothed predicted ``d`` vs ``r_meas``."""
    if rm is None or rp is None:
        rm, rp = E.cell_inputs(table, head)
    per_mat_rhos: list[float] = []
    pooled_m: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []
    rmask_f = np.asarray(row_mask, dtype=float) if row_mask is not None else None
    for M in table.matrices():
        Rm, Rp = E._lay(M, rm), E._lay(M, rp)
        ok = np.isfinite(Rm) & np.isfinite(Rp)
        if ok.sum() < E.MIN_PAIR_CELLS:
            continue
        if rmask_f is not None:
            ok = ok & (E._lay(M, rmask_f) > 0.5)
        Rm_ok, Rp_ok = np.where(ok, Rm, np.nan), np.where(ok, Rp, np.nan)
        Cm, Cp = _dc_nan(Rm_ok), _dc_nan(Rp_ok)
        fin = np.isfinite(Cm) & np.isfinite(Cp)
        if fin.sum() >= 9:
            per_mat_rhos.append(E._rho(Cp[fin], Cm[fin]))
            pooled_m.append(Cm[fin])
            pooled_p.append(Cp[fin])
    c_mean = float(E._mean(per_mat_rhos))
    if pooled_m:
        bm = np.concatenate(pooled_m)
        bp = np.concatenate(pooled_p)
        c_pool = float(E._rho(bp, bm)) if len(bm) >= 9 else np.nan
    else:
        c_pool = np.nan
    return c_mean, c_pool


def _pooled_cell_mag(table: E.Table, head: str) -> float:
    return _cell_mag_dc_nan(table, head)[1]


def per_domain_smooth_nbins(n_domain: int, max_bins: int = PER_DOMAIN_MAX_BINS) -> int:
    """Adaptive per-domain quantile bin count (3..max_bins, targeting >=25 doubles/bin)."""
    return max(3, min(int(max_bins), int(n_domain) // PER_DOMAIN_MIN_BIN_N))


def beyond_per_domain(
    table: E.Table,
    head: str,
    max_bins: int = PER_DOMAIN_MAX_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-domain floor-corrected epistasis residuals ``(r_meas, r_pred)``.

    Inside each domain ``d``, wild-type stability ``dG_wt`` is constant, so smoothing measured ``dddG`` on
    ``x = dG_wt + ddG_A + ddG_B`` is mathematically identical to smoothing on ``ddG_A + ddG_B``.
    Removing ``E_d[dddG | x]`` from labels and ``E_d[dddG' | L_A + L_B]`` from predictions eliminates
    global floor saturation, per-domain floor offsets, and domain-specific floor curvature simultaneously
    without ``dG_wt`` mismatch; any purely floor-driven predictor (such as ``-dG_add``) yields ``r_pred == 0``.
    """
    rm = np.full(table.n, np.nan, dtype=float)
    rp = np.full(table.n, np.nan, dtype=float)
    d, xh = E.predicted_dddg(table, head)
    global_flat = (not np.isfinite(d).any()) or (float(np.nanstd(d)) < E.FLAT)
    for lib_id in np.unique(table.lib):
        sel = table.lib == lib_id
        ok_m = sel & np.isfinite(table.x) & np.isfinite(table.dddG)
        n_m = int(ok_m.sum())
        if n_m >= 3:
            nb_m = per_domain_smooth_nbins(n_m, max_bins=max_bins)
            rm[ok_m] = table.dddG[ok_m] - E.smooth_on(table.x[ok_m], table.dddG[ok_m], nbins=nb_m)
        ok_p = sel & np.isfinite(xh) & np.isfinite(d)
        n_p = int(ok_p.sum())
        if n_p >= 3:
            if global_flat or float(np.nanstd(d[ok_p])) < E.FLAT:
                rp[ok_p] = 0.0
            else:
                nb_p = per_domain_smooth_nbins(n_p, max_bins=max_bins)
                rp[ok_p] = d[ok_p] - E.smooth_on(xh[ok_p], d[ok_p], nbins=nb_p)
    return rm, rp


def _observed_raw_dddg(table: E.Table, head: str) -> np.ndarray:
    """Raw predicted epistasis ``P_h(AB) - (P_add(A) + P_add(B))`` matching ``esm_msr.epi_metrics.naive_rho``."""
    add_singles = (
        (table.PA['add'] + table.PB['add'])
        if ('add' in table.PA and 'add' in table.PB)
        else (table.PA.get(head, 0.0) + table.PB.get(head, 0.0))
    )
    if head in E.WT_REFERENCED:
        ref = E.WT_REFERENCED[head]
        return (table.P[ref] if ref in table.P else table.P[head]) - add_singles
    if head == 'add':
        return table.P['add'] - add_singles
    return table.P[head] - add_singles


def compute_per_domain_epi_matrix(
    table: E.Table,
    head: str = 'epi',
    extended: bool = True,
    max_bins: int = PER_DOMAIN_MAX_BINS,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute per-domain epistasis metrics across the 4-level domain-grouped hierarchy.

    Every metric is evaluated strictly within each domain ``d`` (using per-domain floor smoothing
    ``beyond_per_domain`` for levels 2–4 and unsmoothed double-centered predictions at level 4),
    so bootstrapping over ``[domain x seed]`` reduces to an exact O(B * n_domains) vectorized mean.

    Returns ``(libs, mat_nlibs_x_K, metric_names)``.
    """
    metric_names = list(EPI_EXTENDED_METRICS if extended else EPI_BASE_METRICS)
    libs = np.unique(table.lib)
    n_libs = len(libs)
    mat = np.full((n_libs, len(metric_names)), np.nan, dtype=float)
    if n_libs == 0 or table.n == 0:
        return libs, mat, metric_names

    lib_to_i = {int(lb): i for i, lb in enumerate(libs)}
    m_to_j = {m: j for j, m in enumerate(metric_names)}
    d_obs = _observed_raw_dddg(table, head)
    d_lat, _ = E.predicted_dddg(table, head)
    d_cell = (
        np.where(np.isfinite(d_lat), 0.0, np.nan)
        if ((not np.isfinite(d_lat).any()) or float(np.nanstd(d_lat)) < E.FLAT)
        else d_lat
    )
    rm, rp = beyond_per_domain(table, head, max_bins=max_bins)
    mats = table.matrices()
    mat_libs = [lib_to_i[int(table.lib[M[M >= 0][0]])] for M in mats]
    L_head = table.L[head]

    regimes: list[tuple[str, np.ndarray | None]] = [('', None)]
    if extended:
        regimes.extend([('_gt1', table.x > 1.0), ('_sub0', table.x > 0.0)])

    for sfx, rmask in regimes:
        # Levels 1 & 2: per-domain raw non-additivity and per-domain floor-corrected epistasis
        j_naive = m_to_j[f'naive_rho{sfx}']
        j_beyond = m_to_j[f'beyond_rho{sfx}']
        for li, lb in enumerate(libs):
            sel = (table.lib == lb) if rmask is None else ((table.lib == lb) & rmask)
            if int(sel.sum()) >= 3:
                mat[li, j_naive] = E._rho(d_obs[sel], table.dddG[sel])
                mat[li, j_beyond] = E._rho(rp[sel], rm[sel])

        # Levels 3 & 4 (+ cell_rank): single pass over site-pair matrices grouped by domain
        line_m: list[list[np.ndarray]] = [[] for _ in range(n_libs)]
        line_p: list[list[np.ndarray]] = [[] for _ in range(n_libs)]
        cell_m: list[list[np.ndarray]] = [[] for _ in range(n_libs)]
        cell_p: list[list[np.ndarray]] = [[] for _ in range(n_libs)]
        cmat_r: list[list[float]] = [[] for _ in range(n_libs)]
        crank_r: list[list[float]] = [[] for _ in range(n_libs)]
        rmask_f = rmask.astype(float) if rmask is not None else None

        for M, li in zip(mats, mat_libs):
            # Rank level (cell_rank)
            Y_r = E._lay(M, table.y)
            L_r = E._lay(M, L_head)
            if rmask_f is not None:
                m_keep = E._lay(M, rmask_f) > 0.5
                Y_r = np.where(m_keep, Y_r, np.nan)
                L_r = np.where(m_keep, L_r, np.nan)
            blk_r = E._complete_block(np.where(np.isfinite(L_r), Y_r, np.nan))
            if blk_r is not None:
                Yb, Lb = Y_r[np.ix_(*blk_r)], L_r[np.ix_(*blk_r)]
                rv_r = E._mean([
                    E._rho(E._dc(E._colrank(B_)).ravel(), E._dc(E._colrank(A_)).ravel())
                    for A_, B_ in ((Yb, Lb), (Yb.T, Lb.T))
                ])
                if np.isfinite(rv_r):
                    crank_r[li].append(rv_r)

            # Residual levels (line_rho + cell_mag / cell_mag_pooled)
            Rm = E._lay(M, rm)
            Rp = E._lay(M, rp)
            Dp = E._lay(M, d_cell)
            ok = np.isfinite(Rm) & np.isfinite(Rp)
            if rmask_f is not None:
                ok = ok & (E._lay(M, rmask_f) > 0.5)
            if int(ok.sum()) < E.MIN_PAIR_CELLS:
                continue
            Rm_ok = np.where(ok, Rm, np.nan)
            Rp_ok = np.where(ok, Rp, np.nan)
            Dp_ok = np.where(ok, Dp, np.nan)
            Rm_z = np.where(ok, Rm, 0.0)
            Rp_z = np.where(ok, Rp, 0.0)
            n_ok = float(ok.sum())
            mm, mp = float(Rm_z.sum() / n_ok), float(Rp_z.sum() / n_ok)
            for ax in (0, 1):
                cnt = ok.sum(axis=ax)
                keep = cnt >= E.MIN_LINE
                if keep.any():
                    ck = cnt[keep].astype(float)
                    line_m[li].append(Rm_z.sum(axis=ax)[keep] / ck - mm)
                    line_p[li].append(Rp_z.sum(axis=ax)[keep] / ck - mp)

            Cm, Cp = _dc_nan(Rm_ok), _dc_nan(Dp_ok)
            fin = np.isfinite(Cm) & np.isfinite(Cp)
            if int(fin.sum()) >= 9:
                c_m_v = Cm[fin]
                c_p_v = Cp[fin]
                rv_c = E._rho(c_p_v, c_m_v)
                if np.isfinite(rv_c):
                    cmat_r[li].append(rv_c)
                cell_m[li].append(c_m_v)
                cell_p[li].append(c_p_v)

        j_line = m_to_j[f'line_rho{sfx}']
        j_crank = m_to_j[f'cell_rank{sfx}']
        j_cmag = m_to_j[f'cell_mag{sfx}']
        j_cpool = m_to_j.get(f'cell_mag_pooled{sfx}')
        for li in range(n_libs):
            if line_m[li]:
                lm_v = np.concatenate(line_m[li])
                lp_v = np.concatenate(line_p[li])
                if len(lm_v) >= 3:
                    mat[li, j_line] = E._rho(lp_v, lm_v)
            if crank_r[li]:
                mat[li, j_crank] = float(np.mean(crank_r[li]))
            if cmat_r[li]:
                mat[li, j_cmag] = float(np.mean(cmat_r[li]))
            if j_cpool is not None and cell_m[li]:
                cm_v = np.concatenate(cell_m[li])
                cp_v = np.concatenate(cell_p[li])
                if len(cm_v) >= 9:
                    mat[li, j_cpool] = E._rho(cp_v, cm_v)

    if extended and 'cell_mag_gt0' in m_to_j:
        mat[:, m_to_j['cell_mag_gt0']] = mat[:, m_to_j['cell_mag_sub0']]
    return libs, mat, metric_names


def compute_epi_metrics(table: E.Table, head: str = 'epi', extended: bool = True) -> dict[str, float]:
    """Compute canonical 4-level domain-grouped epistasis-hierarchy metrics (mean across domains)."""
    _libs, mat, metric_names = compute_per_domain_epi_matrix(table, head=head, extended=extended)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        vals = np.nanmean(mat, axis=0) if mat.shape[0] else np.full(len(metric_names), np.nan)
    return {m: float(vals[i]) for i, m in enumerate(metric_names)}


_FORK_STATE: dict = {}


def _precompute_table_worker(task: tuple[tuple[str, int, str], bool]) -> tuple[tuple[str, int, str], np.ndarray]:
    (key, s, head), extended = task
    t = _FORK_STATE['tables'][(key, s)]
    _libs, mat, _mnames = compute_per_domain_epi_matrix(t, head=head, extended=extended)
    return (key, s, head), mat


def boot_epistasis_models(
    tables_by_model_seed: dict[tuple[str, int], E.Table],
    models: list[tuple[str, str, str]],
    B: int = 1000,
    seed: int = 0,
    jobs: int = 1,
    extended: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Run exact vectorized joint [domain x seed] bootstrap across ``models = [(label, key, head), ...]``.

    Because every metric in the 4-level domain-grouped hierarchy is computed independently inside each domain,
    each ``(model, seed)`` table is evaluated exactly once into a ``(n_domains, n_metrics)`` matrix and all
    ``B`` joint domain x seed bootstrap draws are executed via exact vectorized ``einsum`` (< 10 ms for B=10,000).

    Returns ``(summary_df, reps_array_B_x_M_x_K, metric_names)``.
    """
    metric_names = list(EPI_EXTENDED_METRICS if extended else EPI_BASE_METRICS)
    n_metrics = len(metric_names)
    first_key = models[0][1]
    ref_table = next(t for (k, _s), t in sorted(tables_by_model_seed.items()) if k == first_key)
    libs = np.unique(ref_table.lib)
    n_libs = len(libs)

    # 1. Precompute per-domain metric matrices once per unique (key, seed, head)
    unique_jobs: list[tuple[str, int, str]] = []
    seen_jobs: set[tuple[str, int, str]] = set()
    for _disp, key, head in models:
        for (k_, s), _t in sorted(tables_by_model_seed.items()):
            if k_ == key:
                jk = (key, s, head)
                if jk not in seen_jobs:
                    seen_jobs.add(jk)
                    unique_jobs.append(jk)

    per_dom_cache: dict[tuple[str, int, str], np.ndarray] = {}
    if jobs > 1 and len(unique_jobs) >= 6:
        _FORK_STATE.clear()
        _FORK_STATE['tables'] = tables_by_model_seed
        try:
            n_proc = min(int(jobs), len(unique_jobs))
            with get_context('fork').Pool(n_proc) as pool:
                for jk, mat in pool.map(_precompute_table_worker, [(jk, extended) for jk in unique_jobs]):
                    per_dom_cache[jk] = mat
        finally:
            _FORK_STATE.clear()
    else:
        for jk in unique_jobs:
            key, s, head = jk
            _l, mat, _mn = compute_per_domain_epi_matrix(tables_by_model_seed[(key, s)], head=head, extended=extended)
            per_dom_cache[jk] = mat

    # 2. Point estimates and seed SDs
    point_mat = np.full((len(models), n_metrics), np.nan, dtype=float)
    sd_mat = np.full((len(models), n_metrics), np.nan, dtype=float)
    n_seeds_list: list[int] = []
    per_model_tensors: list[tuple[np.ndarray, np.ndarray, str, int]] = []
    for mi, (disp, key, head) in enumerate(models):
        sub_seeds = sorted(s for (k_, s) in tables_by_model_seed if k_ == key)
        ns = len(sub_seeds)
        n_seeds_list.append(ns)
        # (ns, n_libs, n_metrics)
        T_dom = np.stack([per_dom_cache[(key, s, head)] for s in sub_seeds], axis=0)
        fin = np.isfinite(T_dom)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            seed_vals = np.nanmean(T_dom, axis=1)  # (ns, n_metrics)
            point_mat[mi] = np.nanmean(seed_vals, axis=0)
        for j in range(n_metrics):
            sd_mat[mi, j] = seed_sd(seed_vals[:, j])
        fam = model_family_for_seed_pairing(key or disp)
        per_model_tensors.append((np.where(fin, T_dom, 0.0), fin.astype(np.float64), fam, ns))

    # 3. Exact vectorized joint [domain x seed] bootstrap (preserving identical RNG draw order)
    rng = np.random.default_rng(seed)
    fam_ns_pairs = sorted({(fam, ns) for _v, _f, fam, ns in per_model_tensors if ns > 1})
    sw_by_fam_ns = {
        (fam, ns): seed_weights_for_family(fam, ns, B, base_seed=seed) * float(ns)
        for fam, ns in fam_ns_pairs
    }
    counts = np.empty((B, n_libs), dtype=np.float64)
    for b_i in range(B):
        counts[b_i] = rng.multinomial(n_libs, np.full(n_libs, 1.0 / n_libs))

    reps = np.full((B, len(models), n_metrics), np.nan, dtype=float)
    if B > 0:
        ones_sw = np.ones((B, 1), dtype=np.float64)
        for mi, (V_zero, F_mask, fam, ns) in enumerate(per_model_tensors):
            num_d = np.einsum('bl,slk->bsk', counts, V_zero)
            den_d = np.einsum('bl,slk->bsk', counts, F_mask)
            with np.errstate(divide='ignore', invalid='ignore'):
                dom_mean = np.where(den_d > 0.0, num_d / den_d, np.nan)
            sw = sw_by_fam_ns[(fam, ns)] if ns > 1 else ones_sw
            fin_s = np.isfinite(dom_mean)
            num_s = np.einsum('bs,bsk->bk', sw, np.where(fin_s, dom_mean, 0.0))
            den_s = np.einsum('bs,bsk->bk', sw, fin_s.astype(np.float64))
            with np.errstate(divide='ignore', invalid='ignore'):
                reps[:, mi, :] = np.where(den_s > 0.0, num_s / den_s, np.nan)

    rows = []
    for mi, (disp, key, head) in enumerate(models):
        for ji, mname in enumerate(metric_names):
            lo, hi = ci(reps[:, mi, ji]) if B > 0 else (np.nan, np.nan)
            se = float(np.nanstd(reps[:, mi, ji], ddof=1)) if np.isfinite(reps[:, mi, ji]).sum() > 1 else np.nan
            rows.append(dict(
                model=disp,
                key=key,
                head=head,
                metric=mname,
                value=float(point_mat[mi, ji]),
                lo=lo,
                hi=hi,
                se=se,
                seed_sd=float(sd_mat[mi, ji]),
                n_seeds=n_seeds_list[mi],
                n_doubles=int(ref_table.n),
                n_domains=int(n_libs),
                B=int(B),
            ))
    return pd.DataFrame(rows), reps, metric_names
