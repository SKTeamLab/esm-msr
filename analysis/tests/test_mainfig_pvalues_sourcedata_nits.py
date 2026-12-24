"""Regression tests for main-text Figure 3/4 p-value and Source Data submission fixes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _ANALYSIS_DIR.parent
_SCRIPTS_DIR = _ANALYSIS_DIR / 'scripts'
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / 'src'), str(_ANALYSIS_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from enrich_tables_r_rmse_n import _enrich_fig3b_sourcedata_df  # noqa: E402

PVAL_DIR = _ANALYSIS_DIR / 'results' / '00_main_text_figs' / 'pvalues'


def test_fig3b_sourcedata_enrichment_uses_megascale_not_rocklin() -> None:
    df_in = pd.DataFrame([
        dict(benchmark_key='MegaScale', benchmark_label='MegaScale test (33 held-out domains)', model='ESM-MSR', rho=0.831866),
        dict(benchmark_key='x0', benchmark_label='MGnify avg. (5,505 held-out WTs)', model='ESM-MSR', rho=0.6716),
        dict(benchmark_key='x1', benchmark_label='Rocklin avg. (618 held-out WTs)', model='ESM-MSR', rho=0.2728),
        dict(benchmark_key='PG avg', benchmark_label='ProteinGym avg. (176 held-out assays)', model='ESM-MSR', rho=0.5071),
        dict(benchmark_key='Domainome', benchmark_label='Domainome avg. (436 held-out domains)', model='ESM-MSR', rho=0.5395),
    ])
    out = _enrich_fig3b_sourcedata_df(
        df_in,
        ms_stats={'ESM-MSR': (0.832428, 0.641738, 48740, 33)},
        pg_r_map={'ESM-MSR': 0.516191},
        pg_n_var=2367688,
        dom_stats={'ESM-MSR': (0.599507, 1.221980, 451569, 436)},
        mg_stats={
            ('MGnify_heldout_per_wt', 'ESM-MSR'): (0.676650, 0.826279, 268161, 5505),
            ('Rocklin_designs_heldout_per_wt', 'ESM-MSR'): (0.259567, 1.249140, 109552, 618),
        },
    ).set_index('benchmark_key')

    assert int(out.loc['MegaScale', 'n_units']) == 33
    assert int(out.loc['MegaScale', 'n_variants']) == 48740
    assert np.isclose(out.loc['MegaScale', 'pearson_r'], 0.832428)
    assert np.isclose(out.loc['MegaScale', 'rmse'], 0.641738)

    assert int(out.loc['x0', 'n_units']) == 5505
    assert int(out.loc['x1', 'n_units']) == 618
    assert int(out.loc['x1', 'n_variants']) == 109552
    assert int(out.loc['PG avg', 'n_units']) == 176
    assert pd.isna(out.loc['PG avg', 'rmse'])
    assert int(out.loc['Domainome', 'n_units']) == 436

    df_bad = pd.DataFrame([dict(benchmark_key='UnknownBenchmark', model='ESM-MSR', rho=0.5)])
    with pytest.raises(ValueError, match='Unknown Figure 3b benchmark_key'):
        _enrich_fig3b_sourcedata_df(
            df_bad, ms_stats={}, pg_r_map={}, pg_n_var=0, dom_stats={}, mg_stats={},
        )


def test_fig4a_pvalues_fwer_family_matches_fwer_m() -> None:
    df = pd.read_csv(PVAL_DIR / 'figure4a_property_gain_pvalues.csv')
    assert not df['fwer_family'].astype(str).str.contains('_9_comparators').any()
    clean_pw = df[(df['test_type'] == 'pairwise') & (df['fwer_m'].notna())]
    assert len(clean_pw) > 0
    assert (clean_pw['fwer_m'] == 8).all()
    assert clean_pw['fwer_family'].astype(str).str.endswith('_8_comparators').all()


def test_fig4bcd_pvalues_overlap_notes_and_annotation_labels() -> None:
    df = pd.read_csv(PVAL_DIR / 'figure4bcd_screening_pvalues.csv')
    ov_pw = df[
        (df['excluded_training_overlap'] == True)  # noqa: E712
        & df['test_type'].isin(['pairwise', 'curve_mean_pairwise'])
    ]
    assert len(ov_pw) > 0
    for row in ov_pw.itertuples():
        comp = str(row.comparator)
        note = str(row.notes)
        assert f'({comp})' in note, f'Expected ({comp}) in notes, got: {note!r}'

    ann = (PVAL_DIR / 'figure4bcd_screening_pvalues_annotation.txt').read_text(encoding='utf-8')
    assert 'Panels b/c' not in ann
    assert '(Panel d)' not in ann
    assert 'on Panel d' not in ann
    assert 'Panels b--e' in ann
    assert 'Panels f--g' in ann
    assert 'GeoDDG-3D is omitted' in ann


def test_fig3d_pvalues_esmc6b_and_pareto_frontier() -> None:
    df = pd.read_csv(PVAL_DIR / 'figure3d_pareto_pvalues.csv')
    assert (df['B'] == 10000).all()

    esmc6b_ns = df[
        (df['test_type'] == 'pairwise_sigma10')
        & (df['subset_or_metric'] == 'NonStab_PGym_4cat_macro')
        & (df['comparator'] == 'ESMC-6B')
    ]
    assert len(esmc6b_ns) == 1
    # Synced with multi-mutant zero-shot ESMC-6B (17/18 + 1 WT fallback), not stale WT-only 0.379418
    assert float(esmc6b_ns['value_comparator'].iloc[0]) < 0.377

    tr_iut = df[df['test_type'] == 'transfer_only_iut']
    assert set(tr_iut['subset_or_metric']) == {
        'External_Thermo_12sets_pooled',
        'NonStab_PGym_4cat_macro',
        '2D_Pareto_Thermo_AND_NonStab',
    }

    pf15 = df[
        (df['test_type'] == 'pareto_frontier_bootstrap')
        & (df['subset_or_metric'] == '2D_Pareto_frontier_prob (15 complete clean single models)')
    ]
    assert len(pf15) == 15
    top5 = set(pf15.sort_values('value_msr', ascending=False).head(5)['msr_model'])
    assert top5 == {'ESM-MSR', 'ESM-MSR σ=0.5', 'ESMC-6B-MSR', 'ESMC-6B-MSR σ=0.5', 'ProSST'}
