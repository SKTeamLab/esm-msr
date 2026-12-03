"""Automated integrity & hypothesis-audit verification for all Main-Text p-value CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from msr_analysis.stats import holm

REPO_ROOT = Path(__file__).resolve().parents[2]
PVAL_DIR = REPO_ROOT / 'analysis' / 'results' / '00_main_text_figs' / 'pvalues'

MAIN_PVAL_FILES = [
    'figure1b_megascale_stab_destab_pvalues.csv',
    'figure1c_ndcg96_singles_doubles_pvalues.csv',
    'figure1d_doubles_add_vs_epi_pvalues.csv',
    'figure2e_epistasis_hierarchy_pvalues.csv',
    'figure3a_thermostability_pvalues.csv',
    'figure3b_heldout_benchmarks_pvalues.csv',
    'figure3c_proteingym_sigma_pvalues.csv',
    'figure3d_pareto_pvalues.csv',
    'figure4a_property_gain_pvalues.csv',
    'figure4bcd_screening_pvalues.csv',
]

REQUIRED_COLS = {
    'benchmark',
    'subset_or_metric',
    'resampling_unit',
    'test_type',
    'hypothesis',
    'msr_model',
    'comparator',
    'p_one_sided_uncorrected',
    'p_two_sided_uncorrected',
    'fwer_m',
    'p_one_sided_holm',
    'p_two_sided_holm',
    'fwer_family',
    'B',
}


@pytest.mark.parametrize('fname', MAIN_PVAL_FILES)
def test_unified_schema_and_holm_consistency(fname: str) -> None:
    path = PVAL_DIR / fname
    assert path.exists(), f'Missing p-value CSV: {path}'
    ann = path.with_name(path.stem + '_annotation.txt')
    assert ann.exists(), f'Missing companion annotation: {ann}'

    df = pd.read_csv(path)
    assert len(df) > 0, f'Empty CSV: {fname}'
    missing = REQUIRED_COLS - set(df.columns)
    assert not missing, f'{fname} missing columns: {missing}'

    # Every row has an explicit hypothesis and B >= 1000
    assert df['hypothesis'].notna().all(), f'{fname} has NaN hypothesis'
    assert (df['hypothesis'].astype(str).str.strip().str.len() > 10).all(), f'{fname} has empty/short hypothesis'
    assert (df['B'].astype(float) >= 1000).all(), f'{fname} has B < 1000 (min={df["B"].min()})'

    # Uncorrected p-values are finite and in (0, 1]
    for col in ('p_one_sided_uncorrected', 'p_two_sided_uncorrected'):
        vals = df[col].to_numpy(float)
        assert np.isfinite(vals).all(), f'{fname} has non-finite {col}'
        assert ((vals > 0.0) & (vals <= 1.0 + 1e-12)).all(), f'{fname} has out-of-range {col}'

    # Verify exact Holm-Bonferroni within every active FWER family
    active = df[
        df['fwer_family'].notna()
        & (~df['fwer_family'].astype(str).isin({'excluded_from_clean_family', ''}))
    ]
    for fam, grp in active.groupby('fwer_family'):
        # Single-hypothesis families (IUT, macro average, pareto frontier prob) can have multiple independent rows
        if fam in (
            'intersection_union_single_hypothesis',
            'Figure3c_macro_average_single_hypothesis',
            'pareto_frontier_bootstrap_prob',
        ):
            assert (grp['fwer_m'].astype(int) == 1).all(), f'{fname}/{fam} should have fwer_m == 1'
            continue
        m_expected = len(grp)
        assert (grp['fwer_m'].astype(int) == m_expected).all(), (
            f'{fname}/{fam}: fwer_m={grp["fwer_m"].unique()} != len(grp)={m_expected}'
        )
        p1 = grp['p_one_sided_uncorrected'].to_numpy(float)
        p1_h = grp['p_one_sided_holm'].to_numpy(float)
        assert np.allclose(p1_h, holm(p1), atol=1e-5, rtol=1e-4), f'{fname}/{fam}: p_one_sided_holm mismatch'
        assert (p1_h >= p1 - 1e-7).all() and (p1_h <= 1.0 + 1e-7).all()

        p2 = grp['p_two_sided_uncorrected'].to_numpy(float)
        p2_h = grp['p_two_sided_holm'].to_numpy(float)
        assert np.allclose(p2_h, holm(p2), atol=1e-5, rtol=1e-4), f'{fname}/{fam}: p_two_sided_holm mismatch'
        assert (p2_h >= p2 - 1e-7).all() and (p2_h <= 1.0 + 1e-7).all()


def test_figure1_audit_checks() -> None:
    df1b = pd.read_csv(PVAL_DIR / 'figure1b_megascale_stab_destab_pvalues.csv')
    assert (df1b['test_type'] == 'above_zero').sum() >= 9
    assert (df1b['test_type'] == 'iut_beats_all_clean').sum() == 3

    df1c = pd.read_csv(PVAL_DIR / 'figure1c_ndcg96_singles_doubles_pvalues.csv')
    assert (df1c['test_type'] == 'iut_beats_all_clean').sum() == 3

    df1d = pd.read_csv(PVAL_DIR / 'figure1d_doubles_add_vs_epi_pvalues.csv')
    assert not df1d['fwer_family'].astype(str).str.contains('Figure1c_').any()
    assert (df1d['test_type'] == 'within_model_epistatic_vs_additive').sum() >= 8
    assert (df1d['test_type'] == 'iut_beats_all_clean').sum() == 2
    ann1d = (PVAL_DIR / 'figure1d_doubles_add_vs_epi_pvalues_annotation.txt').read_text(encoding='utf-8')
    assert 'ProSST is additive-only' not in ann1d


def test_figure2e_audit_checks() -> None:
    df2e = pd.read_csv(PVAL_DIR / 'figure2e_epistasis_hierarchy_pvalues.csv')
    expected_subsets = {
        'naive_rho (all_doubles)', 'naive_rho_sub0 (dG_add_gt0)',
        'beyond_rho (all_doubles)', 'beyond_rho_sub0 (dG_add_gt0)',
        'pair_rho (all_doubles)', 'pair_rho_sub0 (dG_add_gt0)',
        'line_rho (all_doubles)', 'line_rho_sub0 (dG_add_gt0)',
        'cell_mag_pooled (all_doubles)', 'cell_mag_gt0 (dG_add_gt0)',
    }
    assert expected_subsets.issubset(set(df2e['subset_or_metric']))
    assert not (df2e['comparator'] == 'MutateEverything Stage 2').any()
    assert (df2e['comparator'] == 'Mutate Everything Stage 2').any()
    assert (df2e['test_type'] == 'above_zero_floor').sum() >= 100
    assert (df2e['test_type'] == 'iut_beats_all_clean').sum() == 10
    pw_clean = df2e[(df2e['test_type'] == 'pairwise') & (~df2e['internal_control_or_variant'])]
    assert (pw_clean['fwer_m'].astype(int) == 8).all()


def test_figure3_audit_checks() -> None:
    df3a = pd.read_csv(PVAL_DIR / 'figure3a_thermostability_pvalues.csv')
    assert (df3a['test_type'] == 'iut_beats_all_clean').sum() == 8
    # Schema-v7 check: ESM3-small-open independent true ZS on Ssym should be > 0.50 (was ~0.46 unmasked/pLDDT=0)
    ssym_e3 = df3a[(df3a['benchmark'] == 'Ssym') & (df3a['comparator'] == 'ESM3-small-open')]['value_comparator'].iloc[0]
    assert ssym_e3 > 0.50, f'Expected live schema-v7 ESM3-small-open on Ssym > 0.50, got {ssym_e3}'

    df3b = pd.read_csv(PVAL_DIR / 'figure3b_heldout_benchmarks_pvalues.csv')
    assert {'MGnify_heldout_per_wt', 'Rocklin_designs_heldout_per_wt'}.issubset(set(df3b['benchmark']))
    assert not df3b['benchmark'].str.endswith('_pooled').any(), 'Figure 3b should be strictly per-protein / per-WT'
    assert (df3b['test_type'] == 'pairwise_sigma05').any()
    assert (df3b['test_type'] == 'iut_beats_all_clean').sum() == 4

    df3c = pd.read_csv(PVAL_DIR / 'figure3c_proteingym_sigma_pvalues.csv')
    assert not (df3c['comparator'] == 'ESM-MSR (σ=0)').any(), 'Figure 3c must use ESM3-small-open baseline'
    assert (df3c['comparator'] == 'ESM3-small-open').any()
    for sg_lbl in ('ESM-MSR (σ=0.25)', 'ESM-MSR (σ=0.5)', 'ESM-MSR (σ=0.75)', 'ESM-MSR (σ=1)'):
        alt_lbl = sg_lbl.replace('(σ=1)', '(σ=1.0)')
        assert (df3c['msr_model'].isin({sg_lbl, alt_lbl})).any(), f'Missing {sg_lbl} in figure3c'
    assert (df3c['test_type'] == 'macro_average').any()

    df3d = pd.read_csv(PVAL_DIR / 'figure3d_pareto_pvalues.csv')
    assert {'pairwise_sigma10', 'pairwise_sigma05', 'pareto_claim_iut', 'pareto_frontier_bootstrap'}.issubset(
        set(df3d['test_type'])
    )
    assert {'Biophys2_macro', 'Func3_macro', 'PG_avg'}.issubset(set(df3d['subset_or_metric']))


def test_figure4_audit_checks() -> None:
    df4a = pd.read_csv(PVAL_DIR / 'figure4a_property_gain_pvalues.csv')
    assert not df4a['comparator'].astype(str).str.startswith('Top ').any(), 'Oracle must be excluded from figure4a'
    pw4a = df4a[df4a['test_type'] == 'pairwise']
    assert (pw4a['fwer_m'].astype(int) == 8).all()
    assert (df4a['test_type'] == 'iut_beats_all_clean').sum() == 5

    df4bcd = pd.read_csv(PVAL_DIR / 'figure4bcd_screening_pvalues.csv')
    p4d = df4bcd[df4bcd['benchmark'].str.startswith('Figure4d_PGym')]
    assert (p4d['resampling_unit'] == 'uniprot_x_seed').all(), 'Figure 4d must collapse by UniProt_ID'
    assert (p4d[p4d['benchmark'] == 'Figure4d_PGym_Activity_all_38']['n_units'] == 36).all()
    assert (p4d[p4d['benchmark'] == 'Figure4d_PGym_Activity_enzymes_16']['n_units'] == 16).all()
    assert {'pairwise', 'iut_beats_all_clean', 'vs_random', 'curve_mean_pairwise', 'curve_mean_iut', 'curve_mean_vs_random'}.issubset(
        set(df4bcd['test_type'])
    )
    assert (df4bcd['comparator'] == 'ProteinMPNN One-shot').any()
    assert (df4bcd['comparator'] == 'ESM3-small-open Masked singles').any()
    assert (df4bcd['comparator'] == 'Mutate Everything Stage 1').any()
