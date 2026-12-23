"""Tests for atomic symlink-safe writers, immutable StyleSpec/MODELS, epistasis synthesis, heldout, and scoring."""
import dataclasses
import pickle
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
for _p in (str(_ANALYSIS_DIR), str(_ANALYSIS_DIR / 'scoring')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import resources as RES  # noqa: E402
import score_runs as SR  # noqa: E402
from msr_analysis import data, heldout, models, paths, registry, style  # noqa: E402


def test_atomic_writers_replace_symlinks_without_modifying_targets(tmp_path):
    target_dir = tmp_path / 'authoritative'
    work_dir = tmp_path / 'worktree_cache'
    target_dir.mkdir()
    work_dir.mkdir()

    # 1. Pickle symlink safety
    orig_pkl = target_dir / 'frame.pkl'
    with open(orig_pkl, 'wb') as fh:
        pickle.dump({'orig': 123}, fh)
    orig_pkl_bytes = orig_pkl.read_bytes()
    sym_pkl = work_dir / 'frame.pkl'
    sym_pkl.symlink_to(orig_pkl)
    assert sym_pkl.is_symlink()

    paths.atomic_pickle_dump({'new': 456}, sym_pkl)
    assert not sym_pkl.is_symlink()
    assert orig_pkl.read_bytes() == orig_pkl_bytes
    with open(sym_pkl, 'rb') as fh:
        assert pickle.load(fh) == {'new': 456}

    # 2. CSV symlink safety
    orig_csv = target_dir / 'table.csv'
    orig_csv.write_text('a,b\n1,2\n')
    sym_csv = work_dir / 'table.csv'
    sym_csv.symlink_to(orig_csv)
    paths.atomic_to_csv(pd.DataFrame({'a': [9], 'b': [10]}), sym_csv, index=False)
    assert not sym_csv.is_symlink()
    assert orig_csv.read_text() == 'a,b\n1,2\n'
    assert pd.read_csv(sym_csv).iloc[0].to_dict() == {'a': 9, 'b': 10}

    # 3. Text & raw bytes symlink safety + 0644 mode enforcement
    orig_txt = target_dir / 'note.md'
    orig_txt.write_text('immutable target')
    sym_txt = work_dir / 'note.md'
    sym_txt.symlink_to(orig_txt)
    paths.atomic_write_text(sym_txt, 'worktree local write')
    assert not sym_txt.is_symlink()
    assert orig_txt.read_text() == 'immutable target'
    assert sym_txt.read_text() == 'worktree local write'

    raw_bin = work_dir / 'blob.bin'
    paths.atomic_write_bytes(raw_bin, b'abc123')
    for written_file in (sym_pkl, sym_csv, sym_txt, raw_bin):
        assert stat.S_IMODE(written_file.stat().st_mode) == 0o644


def test_canonical_results_routing_and_fig_prefix_stripping():
    expected_tops = (
        '00_extended_data_figs',
        '00_for_reviewers',
        '00_main_text_figs',
        '00_supplementary_figs',
        '01_megascale',
        '02_thermostability',
        '03_proteingym',
        '04_domainome',
        '05_mgnify',
        '06_summary',
        '07_screening_overview',
        '08_sequence_length',
        '09_ablation',
        '10_inference_resources',
        '99_misc',
    )
    assert paths.CANONICAL_RESULT_TOPS == expected_tops
    assert list(paths.CANONICAL_RESULT_TOPS) == sorted(paths.CANONICAL_RESULT_TOPS)

    assert paths.strip_fig_prefix('fig_best_ddg_vs_k.png') == 'best_ddg_vs_k.png'
    assert paths.strip_fig_prefix('fig5a_epistasis_levels_bars_test.pdf') == 'epistasis_levels_bars_test.pdf'
    assert paths.strip_fig_prefix('fig12bc_foo_bar') == 'foo_bar'
    assert paths.strip_fig_prefix('figure3.png') == 'figure3.png'
    assert paths.strip_fig_prefix('megascale_overview') == 'megascale_overview'

    assert paths.results_dir('megascale', split='capped', create=False) == paths.RESULTS / '01_megascale'
    assert paths.results_dir('megascale', split='mega', create=False) == paths.RESULTS / '01_megascale' / 'mega_splits'
    assert paths.results_dir('epistasis', split='capped', create=False) == paths.RESULTS / '01_megascale' / 'epistasis'
    assert paths.results_dir('epistasis', split='mega', create=False) == paths.RESULTS / '01_megascale' / 'mega_splits' / 'epistasis'
    assert paths.results_dir('pair_heatmaps', split='capped', create=False) == paths.RESULTS / '01_megascale' / 'epistasis' / 'pair_heatmaps'
    assert paths.results_dir('pair_heatmaps', split='mega', create=False) == paths.RESULTS / '01_megascale' / 'mega_splits' / 'epistasis' / 'pair_heatmaps'
    assert paths.results_dir('property_gain', split='capped', create=False) == paths.RESULTS / '01_megascale' / 'screening' / 'property_gain'
    assert paths.results_dir('property_gain', split='mega', create=False) == paths.RESULTS / '01_megascale' / 'mega_splits' / 'screening' / 'property_gain'
    assert paths.results_dir('extended_data_figs', create=False) == paths.EXTENDED_DATA_FIGS_DIR
    assert paths.results_dir('reviewer_reference', create=False) == paths.RESULTS / '00_for_reviewers' / 'reference'
    assert paths.result_base_for_top('01_megascale') == paths.RESULTS
    assert paths.result_base_for_top('02_thermostability') == paths.EXTRA_RESULTS_DIR
    assert paths.results_dir('domainome_screening', create=False) == paths.EXTRA_RESULTS_DIR / '04_domainome' / 'screening'
    assert paths.results_dir('dms3', create=False) == paths.EXTRA_RESULTS_DIR / '99_misc' / 'dms3'
    assert paths.VALIDATION_VS_BENCHMARKS_CSV == paths.RESULTS / '00_for_reviewers' / 'reference' / 'validation_vs_benchmarks.csv'
    assert paths.CORE_RHO_BOOTSTRAP_CSV == paths.CACHE / 'core_rho_bootstrap.csv'

    for retired in (
        '00_core',
        '01_summary',
        '03_tsuboyama',
        '04_dms_domainome',
        '05_proteingym',
        '06_epistasis',
        '07_rmse',
        '08_screening',
        '09_sequence_length',
        '10_leakage_and_reference',
        '12_pair_heatmaps',
        '16_screening_overview',
        '17_gain_fit',
        '18_mgnify',
        '19_rosetta_multi_vs_additive',
        '22_esm_msr_vs_esm3dg',
        '23_pg_ours_vs_published',
        '98_ablation',
        'studies/ablations',
    ):
        with pytest.raises(ValueError):
            paths.results_dir(retired, create=False)


def test_stylespec_and_models_registry_are_immutable():
    spec = registry.MODELS['msrp0:wt']
    assert spec['color'] == '#000000' and spec.color == '#000000'
    with pytest.raises(TypeError):
        spec['color'] = '#ffffff'  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.color = '#ffffff'  # type: ignore[misc]
    with pytest.raises(TypeError):
        registry.MODELS['injected'] = spec  # type: ignore[index]

    overridden = style.style_of('msrp0:wt', overrides={'color': '#123456', 'label': 'Custom'})
    assert overridden.color == '#123456' and overridden.label == 'Custom'
    assert registry.MODELS['msrp0:wt'].color == '#000000'


def test_all_roster_keys_registered_and_ablation_styles_non_conflicting():
    for m in models.ROSTER:
        assert m.name in registry.MODELS
        for attr in ('single', 'multi', 'add', 'epi'):
            key = getattr(m, attr)
            if key:
                assert key in registry.MODELS, f'{m.name}.{attr} = {key!r} missing from registry.MODELS'

    # Ablation styles must never use RING (#c0392b) and must reserve black diamond 'D' for FINAL_p0
    for fam, spec in models.ABLATION_STYLES.items():
        assert spec.color.lower() != '#c0392b'
        if fam != 'FINAL_p0':
            assert spec.marker != 'D'
        assert style.style_of(fam) == spec


def test_synthesize_missing_epi_and_sum_singles_dedup():
    raw_preds = {
        'pmpnn': np.array([[0.8, 0.9]]),
        'pmpnn+': np.array([[0.5, 0.7]]),
        'geoddg': np.array([[1.2, -0.4]]),
        'geoddg+': np.array([[1.0, -0.1]]),
        'rosetta': np.array([[-0.3, 0.2]]),
        'rosetta+': np.array([[-0.2, 0.0]]),
        'esm3dg': np.array([[0.4, 0.6]]),
        'esm3dg+': np.array([[0.3, 0.5]]),
        'ddgemb': np.array([[0.1, 0.2]]),
        'ddgemb+': np.array([[0.0, 0.1]]),
        'msrp0:comb': np.array([[1.5, -0.5]]),
        'msrp0:wt+': np.array([[1.1, -0.3]]),
    }
    syn = data.synthesize_missing_epi(raw_preds)
    for k in ('pmpnn:epi', 'geoddg:epi', 'rosetta:epi', 'esm3dg:epi', 'ddgemb:epi', 'msrp0:epi'):
        assert k in syn
    assert np.allclose(syn['pmpnn:epi'], [[0.3, 0.2]])
    assert np.allclose(syn['msrp0:epi'], [[0.4, -0.2]])

    # Duplicate single IDs in spine: sum_singles uses first occurrence deterministically
    sp = pd.DataFrame({
        'id': ['P_A1G', 'P_A1G', 'P_C2D', 'P_A1G:C2D'],
        'n_mut': [1, 1, 1, 2],
    })
    arr = np.array([1.0, 99.0, 2.5, 0.0])
    summed = data.sum_singles(sp, arr)
    assert summed[3] == pytest.approx(3.5)


def test_heldout_four_part_counts():
    expected = {'domainome': 86, 'proteingym': 41, 'mgnify': 27687, 'rocklin_denovo': 258}
    for ds, want_excl in expected.items():
        excl = heldout.excluded(ds)
        keep = heldout.keep_ids(ds)
        assert len(excl) == want_excl
        assert not (excl & keep)
        assert len(keep) > 0


def test_scoring_consolidation_and_collect_groups(tmp_path):
    pred_dir = tmp_path / 'pred'
    out_dir = tmp_path / 'scored'
    pred_dir.mkdir()
    pd.DataFrame({
        'mut_type': ['A1G', 'C2D', 'E3K', 'A1G:C2D'],
        'code': ['1abc'] * 4,
        'ddG': [-1.0, 0.2, 0.8, 1.4],
        'pred_col': [-0.9, 0.1, 0.9, 1.5],
    }).to_csv(pred_dir / 'external_s669.csv', index=False)

    summary_path, out_df = SR.score_baseline_dir(pred_dir, out_dir, 'test_run', 'pred_col')
    assert summary_path.exists()
    assert out_df.loc['external_s669', 'spearman_all'] == pytest.approx(1.0)
    assert out_df.loc['external_s669', 'n_singles'] == 3
    assert out_df.loc['external_s669', 'n_doubles'] == 1
    assert np.isfinite(out_df.loc['external_s669', 'ndcg@96'])

    assert RES.group_of('external_s669') == 'External'
    assert RES.group_of('dms_MYO_HUMAN_Kung_2025_display') == 'DMS'


def test_b_column_cache_guards(tmp_path):
    # Missing file
    missing = tmp_path / 'missing.csv'
    assert not paths.csv_meets_min_B(missing, 1000)

    # Legacy CSV without B column
    legacy = tmp_path / 'legacy.csv'
    pd.DataFrame({'model': ['ESM-MSR'], 'rho': [0.8]}).to_csv(legacy, index=False)
    assert not paths.csv_meets_min_B(legacy, 100)
    assert not paths.df_meets_min_B(pd.read_csv(legacy), 100)

    # Stale B = 1,000 vs requested B = 10,000
    stale = tmp_path / 'stale.csv'
    pd.DataFrame({'model': ['ESM-MSR', 'SPURS'], 'rho': [0.8, 0.7], 'B': [1000, 1000]}).to_csv(stale, index=False)
    assert paths.csv_meets_min_B(stale, 1000)
    assert paths.csv_meets_min_B(stale, 100)
    assert not paths.csv_meets_min_B(stale, 10000)

    # Mixed rows where one row is below min_B or NaN
    mixed = tmp_path / 'mixed.csv'
    pd.DataFrame({'model': ['A', 'B'], 'B': [10000, 1000]}).to_csv(mixed, index=False)
    assert not paths.csv_meets_min_B(mixed, 10000)
    bad_nan = tmp_path / 'bad_nan.csv'
    pd.DataFrame({'model': ['A', 'B'], 'B': [10000, np.nan]}).to_csv(bad_nan, index=False)
    assert not paths.csv_meets_min_B(bad_nan, 10000)

    # Fresh B = 10,000 satisfies both B = 1,000 and B = 10,000
    fresh = tmp_path / 'fresh.csv'
    pd.DataFrame({'model': ['ESM-MSR'], 'B': [10000]}).to_csv(fresh, index=False)
    assert paths.csv_meets_min_B(fresh, 10000)
    assert paths.csv_meets_min_B(fresh, 1000)


def test_p05_inferred_and_pg_summary_auto_refresh_on_stale_b(tmp_path, monkeypatch):
    from pipelines import p03_proteingym as p03
    from pipelines import p04_mgnify_rocklin as p04
    from pipelines import p05_summary_main as p05

    mg_dir = tmp_path / '05_mgnify'
    pg_dir = tmp_path / '03_proteingym'
    mg_dir.mkdir()
    pg_dir.mkdir()

    def _fake_results_dir(key, split='capped', create=True):
        if key == 'mgnify':
            return mg_dir
        if key == 'proteingym':
            return pg_dir
        raise AssertionError(f'Unexpected key {key}')

    monkeypatch.setattr(p05, 'results_dir', _fake_results_dir)

    # 1. Stale B=1000 mgnify_models_per_scaffold.csv triggers refresh_per_scaffold_models(B=10000)
    stale_mg = pd.DataFrame([dict(
        dataset='MGnify', model='ESM-MSR', readout='Dual-view',
        rho=0.60, sd_seeds=0.01, n_seeds=3, lo=0.58, hi=0.62,
        n_scaffolds=100, n_set=100, coverage=1.0, overlap=False, B=1000,
    )])
    stale_mg.to_csv(mg_dir / 'mgnify_models_per_scaffold.csv', index=False)

    calls_mg: list[int] = []

    def _fake_refresh_mg(B: int):
        calls_mg.append(B)
        df = stale_mg.assign(rho=0.65, B=B)
        df.to_csv(mg_dir / 'mgnify_models_per_scaffold.csv', index=False)
        return df

    monkeypatch.setattr(p04, 'refresh_per_scaffold_models', _fake_refresh_mg)
    res_mg = p05._inferred_models(pooled=False, B=10000)
    assert calls_mg == [10000]
    assert res_mg['MGnify'][1]['ESM-MSR'][0] == pytest.approx(0.65)

    # Second call at B=10000 (or B=1000) must reuse the refreshed B=10000 cache without recomputing
    p05._inferred_models(pooled=False, B=10000)
    p05._inferred_models(pooled=False, B=1000)
    assert calls_mg == [10000]

    # 2. Stale B=1000 pg_summary.csv triggers p03.refresh_pg_summary_tables(B=10000)
    pg_df = pd.DataFrame([dict(model='ESM-MSR', column='PG avg', value=0.45, lo=0.41, hi=0.49, n_dms=176, B=1000)])
    sig_df = pd.DataFrame([dict(model='ESM-MSR σ=0.5', column='PG avg', value=0.46, lo=0.42, hi=0.50, n_dms=176, B=1000)])
    pg_df.to_csv(pg_dir / 'pg_summary.csv', index=False)
    sig_df.to_csv(pg_dir / 'pg_sigma_summary.csv', index=False)

    calls_pg: list[int] = []

    def _fake_refresh_pg(B: int, refresh: bool = False):
        calls_pg.append(B)
        u = pg_df.assign(value=0.48, B=B)
        s = sig_df.assign(B=B)
        u.to_csv(pg_dir / 'pg_summary.csv', index=False)
        s.to_csv(pg_dir / 'pg_sigma_summary.csv', index=False)
        return u, s

    monkeypatch.setattr(p03, 'refresh_pg_summary_tables', _fake_refresh_pg)
    R_out, _, _, _ = p05._read_pg_summary_df(B=10000)
    assert calls_pg == [10000]
    assert float(R_out.loc[R_out['model'] == 'ESM-MSR', 'value'].iloc[0]) == pytest.approx(0.48)

    # Fresh B=10000 cache is reused without recomputing
    p05._read_pg_summary_df(B=10000)
    assert calls_pg == [10000]


def test_p04_prepare_heldout_models_uses_deployed_readout(monkeypatch):
    """p04._prepare_heldout_models must return deployed ESM-MSR (WT on singles, Dual on multi) at sigma=1.0 & 0.5."""
    from msr_analysis.data import Frame
    from pipelines import p04_mgnify_rocklin as p04

    spine = pd.DataFrame({
        'id': ['w1_A1C', 'w1_A1C:D2E', 'w2_G3A', 'w2_G3A:K4L'],
        'code_wt': ['w1', 'w1', 'w2', 'w2'],
        'n_mut': [1, 2, 1, 2],
        'y': [-0.5, -1.2, 0.3, -0.8],
        'dG_wt': [2.5, 2.5, 3.0, 3.0],
        'use': [True, True, True, True],
    })
    fr1 = Frame('mg_s1', spine, {
        'wt': np.array([[1.0, 2.0, 3.0, 4.0], [1.1, 2.1, 3.1, 4.1]]),
        'comb': np.array([[10.0, 20.0, 30.0, 40.0], [10.1, 20.1, 30.1, 40.1]]),
        'wt~': np.array([[100.0, 200.0, 300.0, 400.0], [100.1, 200.1, 300.1, 400.1]]),
        'comb~': np.array([[1000.0, 2000.0, 3000.0, 4000.0], [1000.1, 2000.1, 3000.1, 4000.1]]),
    })
    fr05 = Frame('mg_s05', spine, {
        'wt': fr1.preds['wt'] * 0.5,
        'comb': fr1.preds['comb'] * 0.5,
        'wt~': fr1.preds['wt~'] * 0.5,
        'comb~': fr1.preds['comb~'] * 0.5,
    })

    def _fake_deployed(tpl, seed, src, col, ids, is_sing):
        if tpl == 'spurs_unfrozen_s{}':
            assert col == ('SPURS_single', 'SPURS_multi')
            return np.where(is_sing, np.array([7.0, 8.0, 9.0, 10.0]), np.array([70.0, 80.0, 90.0, 100.0]))
        return None

    monkeypatch.setattr(p04, 'load_mgnify', lambda run, sigma=1.0, heldout=True: fr05 if sigma == 0.5 else fr1)
    monkeypatch.setattr(p04, '_read_chunks', lambda *a, **kw: None)
    monkeypatch.setattr(p04, '_read_chunks_deployed', _fake_deployed)
    monkeypatch.setattr(p04, '_read_harness', lambda *a, **kw: None)
    monkeypatch.setattr(p04, '_read_esm3_wt', lambda *a, **kw: None)
    monkeypatch.setattr(p04, '_read_me_mgnify_stage', lambda *a, **kw: (None, 0))

    assert {'ESM3dG', 'GeoDDG-3D'}.issubset(p04.OVERLAP_MODELS)
    _d, preds = p04._prepare_heldout_models(dict(run='all', src='mgnify'))
    ro1, raw1, pool1 = preds['ESM-MSR']
    assert 'WT-view (singles)' in ro1 and 'Dual-view (multi)' in ro1
    np.testing.assert_allclose(raw1[0], [1.0, 20.0, 3.0, 40.0])
    np.testing.assert_allclose(pool1[0], [100.0, 2000.0, 300.0, 4000.0])

    ro05, raw05, pool05 = preds['ESM-MSR σ=0.5']
    assert 'WT-view (singles)' in ro05 and 'Dual-view (multi)' in ro05
    np.testing.assert_allclose(raw05[0], [0.5, 10.0, 1.5, 20.0])
    np.testing.assert_allclose(pool05[0], [50.0, 1000.0, 150.0, 2000.0])

    ro_sp, raw_sp, _ = preds['SPURS']
    assert 'SPURS (singles)' in ro_sp and 'SPURS-multi' in ro_sp
    np.testing.assert_allclose(raw_sp[0], [7.0, 80.0, 9.0, 100.0])
