"""Tests for msr_analysis.{proteingym,epistasis,screening,structures,tables,style}."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.container import ErrorbarContainer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from msr_analysis import epistasis, paths, proteingym, screening, structures, style, tables  # noqa: E402


def test_pgym_reference_canonical_176_and_legacy_173_counts():
    if not (paths.PGYM / 'pgym_all_models_per_dms.csv').exists():
        pytest.skip('External ProteinGym baseline table not present under MSR_ROOT')
    ref_176 = proteingym.pgym_reference()
    assert len(ref_176) == 176
    assert proteingym.heldout_category_counts() == {
        'Activity': 38,
        'Binding': 13,
        'Expression': 18,
        'OrganismalFitness': 70,
        'Stability': 37,
    }
    ref_173 = proteingym.pgym_reference(drop_large=True, include_fallback_small=False)
    assert len(ref_173) == 173
    ref_217 = proteingym.pgym_reference(heldout=False)
    assert len(ref_217) == 217
    ref_213 = proteingym.pgym_reference(heldout=False, drop_large=True, include_fallback_small=False)
    assert len(ref_213) == 213


def test_boot_pgym_categories_and_sigma_panel():
    rng = np.random.default_rng(11)
    cats_list = ['Activity'] * 6 + ['Binding'] * 5 + ['Expression'] * 5 + ['OrganismalFitness'] * 6 + ['Stability'] * 6
    dms_ids = [f'DMS_{i}' for i in range(len(cats_list))]
    cats = pd.Series(cats_list, index=dms_ids)

    base_means = rng.uniform(0.35, 0.75, size=len(dms_ids))
    no_seed_var = pd.DataFrame({'s1': base_means, 's2': base_means, 's3': base_means}, index=dms_ids)
    with_seed_var = pd.DataFrame({
        's1': base_means - 0.06,
        's2': base_means,
        's3': base_means + 0.06,
    }, index=dms_ids)

    summary, reps = proteingym.boot_pgym_categories(
        {'ModelFixed': no_seed_var, 'ModelSeeded': with_seed_var},
        cats,
        B=400,
        seed=9,
    )
    pg_fixed = summary[(summary['model'] == 'ModelFixed') & (summary['column'] == 'PG avg')].iloc[0]
    pg_seeded = summary[(summary['model'] == 'ModelSeeded') & (summary['column'] == 'PG avg')].iloc[0]
    assert pg_fixed['value'] == pytest.approx(pg_seeded['value'])
    # Joint [assay x seed] bootstrap captures triplicate seed variance, widening the CI
    assert np.std(reps['ModelSeeded']['PG avg']) > np.std(reps['ModelFixed']['PG avg'])
    assert pg_seeded['seed_sd_pg_avg'] > 0.05

    # Verify official ProteinGym (UniProt_ID, category) grouping weights multi-assay proteins once per unit
    u_ids = ['DMS_A1', 'DMS_A2', 'DMS_A3', 'DMS_B1', 'DMS_E1', 'DMS_O1', 'DMS_S1']
    u_cats = pd.Series(['Activity', 'Activity', 'Activity', 'Binding', 'Expression', 'OrganismalFitness', 'Stability'], index=u_ids)
    u_ups = pd.Series(['PROT_DUP', 'PROT_DUP', 'PROT_SINGLE', 'PROT_B', 'PROT_E', 'PROT_O', 'PROT_S'], index=u_ids)
    # PROT_DUP has two assays (0.90, 0.90 -> unit mean 0.90), PROT_SINGLE has 0.10 -> official Activity mean = 0.50 (NOT 0.633)
    u_scores = pd.Series([0.90, 0.90, 0.10, 0.40, 0.60, 0.50, 0.80], index=u_ids)
    means_off = proteingym.pgym_category_means(u_scores, u_cats, uniprots=u_ups)
    assert means_off['Activity'] == pytest.approx(0.50)
    assert means_off['PG avg'] == pytest.approx(np.mean([0.50, 0.40, 0.60, 0.50, 0.80]))
    u_sum, _ = proteingym.boot_pgym_categories({'M': pd.DataFrame({'s1': u_scores})}, u_cats, B=100, seed=5, uniprots=u_ups)
    u_act = u_sum[(u_sum['model'] == 'M') & (u_sum['column'] == 'Activity')].iloc[0]
    u_pg = u_sum[(u_sum['model'] == 'M') & (u_sum['column'] == 'PG avg')].iloc[0]
    assert u_act['value'] == pytest.approx(0.50)
    assert int(u_act['n_dms']) == 3 and int(u_act['n_units']) == 2
    assert u_pg['value'] == pytest.approx(means_off['PG avg'])
    assert int(u_pg['n_dms']) == 7 and int(u_pg['n_units']) == 6

    # Verify draw_property_sigma_panel renders cleanly and leaves rcParams untouched
    rc_before = dict(plt.rcParams)
    sig_df = pd.DataFrame({
        'assay': dms_ids,
        'category': cats_list,
        'rho_dep_0.0': base_means - 0.05,
        'rho_dep_0.5': base_means + 0.02,
        'rho_dep_1.0': base_means + 0.05,
        'd_0.5': np.full(len(dms_ids), 0.07),
        'd_1.0': np.full(len(dms_ids), 0.10),
        'leaked': [False] * len(dms_ids),
    })
    pvals = proteingym.sigma_delta_pvalues(sig_df, B=200, seed=3)
    assert 'p_bonf' in pvals.columns and 'p_wilcoxon_bonf' in pvals.columns
    assert 'p_holm' in pvals.columns and 'p_wilcoxon_holm' in pvals.columns
    fig, ax = plt.subplots(figsize=(8, 3.5))
    proteingym.draw_property_sigma_panel(ax, sig_df, pvals, compact=True)
    plt.close(fig)
    assert plt.rcParams['savefig.dpi'] == rc_before['savefig.dpi']


def _toy_epistasis_spine() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(21)
    aas = ('C', 'D', 'F', 'H', 'I')
    rows = []
    wt_preds, comb_preds = [], []
    for d_idx in range(3):
        code = f'DOM{d_idx}'
        dg_wt = 2.2 + 0.3 * d_idx
        singles_y = {}
        # Singles at positions 1 and 2 (5 substitutions each -> 25 complete double cells per domain)
        for pos in (1, 2):
            for aa_i, aa in enumerate(aas):
                y_s = -1.2 + 0.45 * aa_i + rng.normal(scale=0.05)
                singles_y[(pos, aa)] = y_s
                rows.append({
                    'code': code, 'mut': f'A{pos}{aa}', 'y': y_s,
                    'dddG_ML': np.nan, 'dG_wt': dg_wt, 'use': True,
                })
                wt_preds.append(y_s + rng.normal(scale=0.04))
                comb_preds.append(y_s + rng.normal(scale=0.04))
        for aa1 in aas:
            for aa2 in aas:
                add_y = singles_y[(1, aa1)] + singles_y[(2, aa2)]
                epi_true = 0.35 * singles_y[(1, aa1)] * singles_y[(2, aa2)] + rng.normal(scale=0.03)
                y_d = add_y + epi_true
                rows.append({
                    'code': code, 'mut': f'A1{aa1}:A2{aa2}', 'y': y_d,
                    'dddG_ML': epi_true, 'dG_wt': dg_wt, 'use': True,
                })
                wt_p = add_y + rng.normal(scale=0.05)
                cb_p = add_y + 0.85 * epi_true + rng.normal(scale=0.05)
                wt_preds.append(wt_p)
                comb_preds.append(cb_p)
    return pd.DataFrame(rows), np.asarray(wt_preds), np.asarray(comb_preds)


def test_epistasis_make_resample_and_boot_models():
    sp, wt_p, cb_p = _toy_epistasis_spine()
    tab = epistasis.make_epi_table(sp, wt_p, cb_p, comb=cb_p, heads=('epi', 'add'))
    assert tab.n == 75
    m_base = epistasis.compute_epi_metrics(tab, head='epi', extended=False)
    assert m_base['naive_rho'] > 0.6
    m_ext = epistasis.compute_epi_metrics(tab, head='epi', extended=True)
    assert np.isfinite(m_ext['cell_mag']) and np.isfinite(m_ext['cell_mag_pooled'])

    # Verify _dc_nan retains sparse matrices with >=3 valid cells per row/col and zeros out row/col means
    M = np.arange(16, dtype=float).reshape(4, 4) ** 1.3
    M[0, 0] = np.nan
    M[3, 3] = np.nan
    C = epistasis._dc_nan(M, min_line=3, n_iter=12)
    assert np.isfinite(C).sum() == 14
    assert np.allclose(np.nanmean(C, axis=1), 0.0, atol=1e-6)
    assert np.allclose(np.nanmean(C, axis=0), 0.0, atol=1e-6)

    # Cloning domain 0 twice must produce 2 distinct pair matrices rather than colliding in one matrix
    dom0 = np.flatnonzero(tab.lib == 0)
    idx = np.concatenate([dom0, dom0])
    rep = np.concatenate([np.zeros(len(dom0), dtype=int), np.ones(len(dom0), dtype=int)])
    cloned = epistasis.resample_epi_table(tab, idx, rep)
    assert len(np.unique(cloned.pair)) == 2 * len(np.unique(tab.pair[dom0]))
    assert len(cloned.matrices()) == 2

    tables_map = {
        ('msrp0', 1): tab,
        ('msrp0', 2): epistasis.make_epi_table(sp, wt_p, cb_p + 0.01, comb=cb_p + 0.01, heads=('epi', 'add')),
        ('msrp0', 3): epistasis.make_epi_table(sp, wt_p, cb_p - 0.01, comb=cb_p - 0.01, heads=('epi', 'add')),
        ('single_seed', 1): tab,
    }
    models_spec = [('ESM-MSR', 'msrp0', 'epi'), ('SingleSeed', 'single_seed', 'epi')]
    df_out, reps, mnames = epistasis.boot_epistasis_models(tables_map, models_spec, B=25, seed=4, jobs=1, extended=False)
    assert reps.shape == (25, 2, len(mnames))
    assert np.isfinite(reps[:, :, mnames.index('naive_rho')]).all()
    assert len(df_out) == 2 * len(mnames)

    # Verify p06 fast bootstrap kernel matches EPI_LIB.boot_epistasis_models to <1e-12
    from pipelines import p06_epistasis_hierarchy as p06
    df_slow, reps_slow, m_slow = epistasis.boot_epistasis_models(tables_map, models_spec, B=15, seed=11, jobs=1, extended=True)
    df_fast, reps_fast, m_fast = p06._fast_boot_epistasis_models(tables_map, models_spec, B=15, seed=11, jobs=1)
    assert m_slow == m_fast
    assert np.allclose(df_fast['value'].to_numpy(float), df_slow['value'].to_numpy(float), atol=1e-12, equal_nan=True)
    assert np.allclose(reps_fast, reps_slow, atol=1e-12, equal_nan=True)

    # Per-domain grouping guarantees: (1) invariance to arbitrary domain offsets, (2) exact 0.0 for -dG_add floor predictor
    dom_offsets = sp['code'].map({'DOM0': -3.5, 'DOM1': 0.0, 'DOM2': +4.2}).to_numpy(float)
    is_dbl = sp['mut'].str.contains(':').to_numpy()
    tab_shift = epistasis.make_epi_table(sp, wt_p, cb_p + np.where(is_dbl, dom_offsets, 0.0), comb=cb_p + np.where(is_dbl, dom_offsets, 0.0), heads=('epi', 'add'))
    m_orig = epistasis.compute_epi_metrics(tab, head='epi', extended=True)
    m_shift = epistasis.compute_epi_metrics(tab_shift, head='epi', extended=True)
    for k in ('naive_rho', 'beyond_rho', 'line_rho', 'cell_mag_pooled'):
        assert m_shift[k] == pytest.approx(m_orig[k], abs=1e-12)

    wt_true = sp['y'].to_numpy(float)
    neg_dg_wt = -sp['dG_wt'].to_numpy(float)
    tab_floor = epistasis.make_epi_table(sp, wt_true, neg_dg_wt, comb=neg_dg_wt, heads=('epi', 'add'))
    m_floor = epistasis.compute_epi_metrics(tab_floor, head='epi', extended=True)
    for k in ('beyond_rho', 'line_rho', 'cell_mag_pooled', 'beyond_rho_sub0', 'line_rho_sub0', 'cell_mag_pooled_sub0'):
        if np.isfinite(m_floor[k]):
            assert m_floor[k] == pytest.approx(0.0, abs=1e-12)


def test_screening_pooled_gain_disambiguation_tie_jitter_and_fixed_cohort():
    # Pool where top-scoring items include destabilizing (negative y) variants
    scores = np.array([10.0, 9.0, 1.0, 0.0, -1.0, -2.0])
    y = np.array([1.0, -0.4, -1.0, -1.5, -2.0, -2.5])
    clusters = np.array(['P1', 'P1', 'P2', 'P2', 'P3', 'P3'])
    pooled = screening.pooled_screen(scores, y, clusters, K=2, tau=0.5, B=50, seed=0)
    assert pooled['mean_y'][0] == pytest.approx((1.0 - 0.4) / 2.0)
    assert pooled['gain'][0] == pytest.approx(pooled['mean_y'][0])
    assert pooled['rectified_gain'][0] == pytest.approx(1.0)
    assert pooled['rectified_gain_mean'][0] == pytest.approx(0.5)

    # Identical tied scores pick deterministic prefix in both protein_screen and pooled_screen
    tied = np.zeros(6)
    ps = screening.protein_screen(tied, y, K=2, tau=0.5)
    ps_pool = screening.pooled_screen(tied, y, clusters, K=2, tau=0.5, B=20, seed=0)
    assert ps is not None
    assert ps['gain'] == pytest.approx(ps_pool['rectified_gain'][0])

    # Fixed cohort across K-sweep: protein P_small (6 variants) is excluded at K=1 when max(Ks)=20 requires >= 10 variants
    groups = np.array(['P_small'] * 6 + ['P_big1'] * 15 + ['P_big2'] * 15)
    sc_curve = np.linspace(0.0, 1.0, len(groups))
    y_curve = sc_curve - 0.3
    curve = screening.per_protein_curve(groups, sc_curve, y_curve, Ks=[1, 5, 10, 20], B=40, seed=0)
    assert set(curve['n_proteins'].unique()) == {2}

    # Random-model baseline: prefix-nested across K (monotone rand_rec and rand_best) and unbiased hit rate
    y_rand = np.linspace(-1.0, 1.0, 200)
    s1 = screening.protein_screen(y_rand, y_rand, K=1, tau=0.5)
    s5 = screening.protein_screen(y_rand, y_rand, K=5, tau=0.5)
    s20 = screening.protein_screen(y_rand, y_rand, K=20, tau=0.5)
    assert s1 is not None and s5 is not None and s20 is not None
    assert s1['rand_rec'] <= s5['rand_rec'] <= s20['rand_rec']
    assert s1['rand_best'] <= s5['rand_best'] <= s20['rand_best']
    assert abs(s20['rand_hit'] - float((y_rand > 0.5).mean())) < 0.02
    assert abs(s20['rand_gain'] / 20.0 - float(np.maximum(y_rand, 0.0).mean())) < 0.02


def test_structures_pdb_virtual_cb_and_mutation_parsers(tmp_path):
    assert structures.parse_mutations('WT') == []
    assert structures.parse_mutations('A12C:M-3V,G45*') == [('A', 12, 'C'), ('M', -3, 'V'), ('G', 45, '*')]
    assert structures.parse_mutations('bad_token') is None

    pdb_text = '\n'.join([
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  ',
        'ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C  ',
        'ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C  ',
        'ATOM      4  CB  ALA A   1       1.988  -0.773  -1.206  1.00 20.00           C  ',
        'ATOM      5  CB BALA A   1       9.999   9.999   9.999  0.50 20.00           C  ',  # altloc B ignored
        'ATOM      6  N   GLY A   2       3.300   1.600   0.000  1.00 20.00           N  ',
        'ATOM      7  CA  GLY A   2       3.950   2.900   0.000  1.00 20.00           C  ',
        'ATOM      8  C   GLY A   2       5.460   2.800   0.000  1.00 20.00           C  ',
    ]) + '\n'
    pdb_file = tmp_path / 'toy.pdb'
    pdb_file.write_text(pdb_text)

    res = structures.load_pdb_residues(pdb_file)
    seq, nums = structures.pdb_sequence(res)
    assert seq == 'AG' and nums == [1, 2]
    # Altloc B must be ignored on Ala 1
    assert np.allclose(res[1]['cb'], [1.988, -0.773, -1.206])
    # Glycine 2 has no CB atom -> reconstructed tetrahedral virtual CB (~1.52 A from CA)
    gly_ca_cb = np.linalg.norm(res[2]['cb'] - res[2]['ca'])
    assert 1.45 < gly_ca_cb < 1.60

    dmat = structures.cb_distance_matrix(res)
    assert dmat.shape == (3, 3) and np.isnan(dmat[0, 1])
    assert dmat[1, 2] == pytest.approx(structures.pair_cb_distance(res, 1, 2))


def test_tables_write_stat_table_and_raincloud_ci_whiskers(tmp_path):
    df = pd.DataFrame({
        'model': ['ESM-MSR', 'ThermoMPNN_1'],
        'rho': [0.71234, 0.64567],
        'delta': [0.0, -0.06667],
    })
    bold = pd.DataFrame({'model': [True, False], 'rho': [True, False], 'delta': [False, False]})
    cols = {'model': 'Model', 'rho': 'Spearman ρ', 'delta': 'Δρ'}
    written = tables.write_stat_table(df, tmp_path / 'bench_summary', columns=cols, bold_mask=bold, tex=True, caption='Summary_1')
    assert set(written.keys()) == {'csv', 'md', 'tex'}
    md_txt = written['md'].read_text()
    tex_txt = written['tex'].read_text()
    assert '**0.7123**' in md_txt
    assert r'\textbf{0.7123}' in tex_txt and r'ThermoMPNN\_1' in tex_txt and r'$\rho$' in tex_txt

    # Verify raincloud renders [lo, hi] 95% CI whisker container (fixing dropped-CI bug in 14_property_category_gain)
    fig, ax = plt.subplots(figsize=(3, 3))
    vals = np.linspace(0.2, 0.8, 20)
    style.raincloud(ax, 0.0, vals, color='#2a78d6', mean=0.50, lo=0.41, hi=0.59)
    err_containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    assert len(err_containers) == 1
    plt.close(fig)


def test_align_me2_preds_order_invariant_tokens():
    """Verify MutateEverything Stage 2 join matches reversed double-mutant tokens (e.g. SPG1_STRSG_Olson_2014)."""
    dm2 = pd.DataFrame({
        'mut_info': ['A10V', 'Y229A:K230F', 'D5E:A1C:G9S'],
        'ddg_pred': [1.25, -2.50, 0.75],
    })
    ren_s = pd.Series(['A10V', 'K230F:Y229A', 'G9S:D5E:A1C'])
    mut_s = pd.Series(['A10V', 'K230F:Y229A', 'G9S:D5E:A1C'])
    aligned = proteingym.align_me2_preds(dm2, ren_s, mut_s)
    # Negated ddg_pred (higher = fitter) with 100% match across reversed multi-mutant token orders
    np.testing.assert_allclose(aligned, np.array([-1.25, 2.50, -0.75]))

    # Also verify fallback to mutant column when mut_info uses PDB numbering rather than renumbered indices
    dm2_pdb = pd.DataFrame({
        'mut_info': ['Y229A:K230F'],
        'ddg_pred': [-3.0],
    })
    aligned_pdb = proteingym.align_me2_preds(
        dm2_pdb,
        pd.Series(['K2F:Y1A']),
        pd.Series(['K230F:Y229A']),
    )
    np.testing.assert_allclose(aligned_pdb, np.array([3.0]))


def test_draw_cat_spans_exact_midpoints_and_parity():
    """Verify _draw_cat_spans uses exact gap/2 midpoints, flush outer edges, and Fig. 1 parity."""
    from analysis.pipelines import p09_screening as p09

    # Case 1: with leading 'oracle' group (Fig. 4a layout: Grey / White / Grey / White)
    cols_oracle = (
        [{'cat': 'oracle'}]
        + [{'cat': 'zeroshot'}] * 3
        + [{'cat': 'transfer'}] * 5
        + [{'cat': 'supervised'}] * 2
    )
    gap = 0.22
    xpad = (0.54, 0.54)
    xs, spans = style.layout_grouped_columns(cols_oracle, gap=gap)
    fig, ax = plt.subplots(figsize=(6, 3))
    p09._draw_cat_spans(ax, xs, spans, headers=False, xpad=xpad, gap=gap)
    # Exactly 2 shaded bands: oracle (i=0) and transfer (i=2)
    rects = sorted(
        ((p.get_x(), p.get_x() + p.get_width()) for p in ax.patches),
        key=lambda t: t[0],
    )
    assert len(rects) == 2
    # Oracle flush to left frame and stops at exact midpoint between x=0.0 and x=1.22 (0.61)
    assert rects[0] == pytest.approx((-0.54, 0.61))
    # Transfer spans exact midpoints: (3.22 + 4.44)/2 = 3.83 and (8.44 + 9.66)/2 = 9.05
    assert rects[1] == pytest.approx((3.83, 9.05))
    assert rects[0][1] < rects[1][0]  # zero overlap
    plt.close(fig)

    # Case 2: without 'oracle' (White / Grey / White matching Main Fig. 1)
    cols_no_oracle = [{'cat': 'zeroshot'}] * 3 + [{'cat': 'transfer'}] * 4 + [{'cat': 'supervised'}] * 2
    xs2, spans2 = style.layout_grouped_columns(cols_no_oracle, gap=0.7)
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    p09._draw_cat_spans(ax2, xs2, spans2, headers=False, xpad=(0.7, 0.75), gap=0.7)
    rects2 = [(p.get_x(), p.get_x() + p.get_width()) for p in ax2.patches]
    assert len(rects2) == 1
    assert rects2[0] == pytest.approx((2.85, 7.55))
    plt.close(fig2)
