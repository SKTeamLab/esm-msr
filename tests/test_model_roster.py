"""analysis/msr_analysis/models.py: one roster (order, colour, version keys) that registry, external and style all derive from."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'analysis'))
from msr_analysis import models as M  # noqa: E402
from msr_analysis import registry, style  # noqa: E402
from msr_analysis.external import EXT_MODELS, EXT_ORDER  # noqa: E402


def test_order_is_zero_shot_then_transfer_then_supervised_then_megascale():
    assert M.ORDER[:10] == ['ProSST', 'ProteinMPNN', 'ESM3-small-open', 'ESM-MSR σ=0.5', 'ESM-MSR', 'MutateEverything', 'ThermoMPNN', 'SPURS', 'GeoDDG-3D', 'Rosetta']
    assert M.ORDER[10] == 'ESM3ΔG'                                  # ESM3ΔG ends the supervised models
    assert [m.group for m in M.ROSTER] == sorted((m.group for m in M.ROSTER), key=M.GROUP_ORDER_INDEX.get)
    assert EXT_ORDER == M.UNIFIED == [n for n in M.ORDER if n not in ('ESM-MSR σ=0.5', 'ESMtherm', 'IFUM', 'DDGemb', 'DDMut')]


def test_spurs_published_is_kept_out_of_main_roster():
    assert 'SPURS published*' not in M.BY_NAME
    assert not [m for m in M.ROSTER if 'spurs' in m.name.lower() and 'pub' in m.name.lower()]
    assert not [k for k in M.KEY_MODEL if k.startswith('spurspub')]
    # spurspub* keys may exist in registry.MODELS strictly for Canonical MegaScale SI tables
    assert set(k for k in registry.MODELS if k.startswith('spurspub')) <= {'spurspub', 'spurspubm', 'spurspubm:epi'}


def test_main_models_have_distinct_colours_and_family_markers():
    main = [m for m in M.ROSTER if m.group != 'megascale' and not m.sigma]
    assert len({m.color for m in main}) == len(main)
    assert {m.marker for m in main} == {'^', 'o', 's'}


def test_registry_and_external_take_their_style_from_the_roster():
    for key, spec in registry.MODELS.items():
        m = M.BY_NAME[spec['model']]
        assert spec['color'] == m.color or key.startswith(('ifum_esmfold', 'tmpnnpub', 'tmpnndpub', 'spurspub'))  # lighter shade for alternate/published references
        assert spec['marker'] == m.marker
    for name, spec in EXT_MODELS.items():
        assert spec['color'] == M.BY_NAME[name].color and spec['marker'] == M.BY_NAME[name].marker


def test_only_the_final_esm_msr_is_registered_and_it_is_never_called_p0():
    assert 'msrp0:wt' in registry.MODELS and 'msrp0:comb' in registry.MODELS
    assert not [k for k in registry.MODELS if k.startswith(('msr:', 'msrdev', 'msrrel:', 'msrsmall'))]
    assert not [s['label'] for s in registry.MODELS.values() if 'p0' in s['label'] or 'devel' in s['label'] or 'baseline' in s['label']]


def test_singles_version_is_hollow_and_doubles_version_filled():
    assert style.marker_kwargs('msrp0:wt')['mfc'] in ('none', 'white') and style.marker_kwargs('msrp0:comb')['mfc'] not in ('none', 'white')
    assert style.marker_kwargs('me1')['mfc'] in ('none', 'white') and style.marker_kwargs('me2')['mfc'] not in ('none', 'white')
    assert style.marker_kwargs('geoddg')['mfc'] not in ('none', 'white')     # one version: filled


def test_every_variant_is_scored_by_the_version_that_fits_it():
    esm = M.BY_NAME['ESM-MSR']
    assert (esm.single, esm.multi) == ('msrp0:wt', 'msrp0:comb') and esm.views == ('WT-view', 'Dual-view')
    assert (M.BY_NAME['MutateEverything'].single, M.BY_NAME['MutateEverything'].multi) == ('me1', 'me2')
    assert (M.BY_NAME['ThermoMPNN'].single, M.BY_NAME['ThermoMPNN'].multi) == ('tmpnn', 'tmpnnd')
    assert (M.BY_NAME['SPURS'].single, M.BY_NAME['SPURS'].multi) == ('spurs', 'spursm')
    assert (M.BY_NAME['ESM3-small-open'].single, M.BY_NAME['ESM3-small-open'].multi) == ('msrrel@0:wt', 'msrrel@0:comb')
    assert M.version_label('ESM-MSR', 1) == 'ESM-MSR Dual-view' and M.version_label('ThermoMPNN', 1) == 'ThermoMPNN-D'


def test_unknown_model_has_no_grey_default():
    with pytest.raises(KeyError):
        style.style_of('some:new:model')


def test_bar_columns():
    c = M.column('ESM-MSR', 'all')
    assert (c['single'], c['double'], c['cat']) == ('msrp0:wt', 'msrp0:comb', 'transfer')
    assert M.column('ProSST', 'pair')['double'] == 'prosst:comb'             # dual-view unmasked
    assert M.column('ESM3ΔG', 'pair')['single'] == 'esm3dg+' and M.column('ESM3ΔG', 'epi')['double'] == 'esm3dg:epi'
    assert M.column('ProSST', 'epi')['double'] == 'prosst:epi'               # dual-view epistasis
    assert M.ordered(['SPURS', 'ProSST', 'ESM3ΔG', 'ESM-MSR']) == ['ProSST', 'ESM-MSR', 'SPURS', 'ESM3ΔG']


def test_esm3dg_is_never_scored_on_megascale_data(tmp_path, monkeypatch):
    """ESM3ΔG's training data overlap the Megascale (Tsuboyama) libraries: no predictions on those sets, no rows in the core table."""
    import numpy as np
    import pandas as pd
    from msr_analysis import common, data

    assert set(data.NO_ESM3DG) == set(registry.TSU_CAPPED) | set(registry.TSU_MEGA)
    synthetic = pd.DataFrame([
        {'dataset': 'tsuboyama_capped_test', 'subset': 'single', 'model': 'esm3dg', 'rho': 0.85},
        {'dataset': 'tsuboyama_mega_test', 'subset': 'double', 'model': 'esm3dg+', 'rho': 0.80},
        {'dataset': 'tsuboyama_capped_val', 'subset': 'double', 'model': 'esm3dg:epi', 'rho': 0.30},
        {'dataset': 's669', 'subset': 'single', 'model': 'esm3dg', 'rho': 0.55},
        {'dataset': 'tsuboyama_capped_test', 'subset': 'single', 'model': 'msrp0:wt', 'rho': 0.88},
    ])
    csv_path = tmp_path / 'rho_bootstrap.csv'
    synthetic.to_csv(csv_path, index=False)
    d = common.load_rho_df(csv_path)
    assert not d[d.model.str.startswith('esm3dg') & d.dataset.isin(data.NO_ESM3DG)].shape[0]
    assert d[d.model.str.startswith('esm3dg')].shape[0] == 1 and d[d.model.str.startswith('esm3dg')].iloc[0]['dataset'] == 's669'

    spine = pd.DataFrame({'id': ['P1_A1G'], 'group': ['P1'], 'n_mut': [1], 'use': [True], 'y': [0.1]})
    preds = {'esm3dg': np.array([[0.2]]), 'esm3dg+': np.array([[0.2]]), 'msrp0:wt': np.array([[0.15]])}
    monkeypatch.setattr(data, '_load_frame', lambda ds, refresh=False, check_sources=False: data.Frame(ds, spine, dict(preds)))
    monkeypatch.setattr(data, '_maybe_attach_msrp0_s05', lambda fr, ds: fr.preds)
    tsu_fr = data.load_frame('tsuboyama_capped_test')
    assert not [k for k in tsu_fr.preds if k.startswith('esm3dg')] and 'msrp0:wt' in tsu_fr.preds
    ext_fr = data.load_frame('s669')
    assert 'esm3dg' in ext_fr.preds and 'esm3dg:epi' in ext_fr.preds
