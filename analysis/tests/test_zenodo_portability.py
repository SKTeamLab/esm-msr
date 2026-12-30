"""Portability and Zenodo unpack tests for public family slugs, ssym WT clustering, slim MGnify, p06 guards, and release metadata."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from msr_analysis import data, external, final_runs, mgnify, paths
from pipelines import p01_benchmarks_external as p01
from pipelines import p05_summary_main as p05
from pipelines import p06_epistasis_hierarchy as p06


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ssym_wt_cluster_uses_task_csv_without_legacy_baseline_dir(tmp_path, monkeypatch):
    tasks_dir = tmp_path / 'tasks'
    tasks_dir.mkdir()
    rows = []
    for i in range(30):
        wt = f'WT{i % 15:02d}'
        code = f'V{i:03d}'
        rows.append({
            'id': f'{code}_A1G',
            'row_id': i,
            'code': code,
            'wt_code': wt,
            'group': code,
            'truth': -0.5 + 0.05 * i,
            'mut_type': 'A1G',
            'ref_seq': 'ACDEFGHIK',
        })
    pd.DataFrame(rows).to_csv(tasks_dir / 'ssym.csv.gz', index=False)

    monkeypatch.setattr(data, 'TASKS', tasks_dir)
    monkeypatch.setattr(data, 'MSR', tmp_path / 'empty_msr_predictions')

    sp = data.build_spine('ssym')
    assert sp['cluster'].nunique() == 15
    assert list(sp['cluster']) == [f'WT{i % 15:02d}' for i in range(30)]


def test_family_slug_map_is_bijective_and_covers_all_physical_families():
    fwd = paths.FAMILY_TO_PUBLIC_SLUG
    rev = paths.PUBLIC_SLUG_TO_FAMILY
    assert len(fwd) == len(rev) == 43
    for fam, slug in fwd.items():
        assert rev[slug] == fam
        assert 'FINAL_' not in slug
        assert paths.public_family_slug(fam) == slug

    physical_fams = [f for f in final_runs.FAMILIES if '@' not in f]
    missing = [f for f in physical_fams if f not in fwd]
    assert missing == [], f'Physical FAMILIES missing from FAMILY_TO_PUBLIC_SLUG: {missing}'


def test_resolve_family_dir_and_bench_dir_support_public_slug_and_legacy_fallback(tmp_path, monkeypatch):
    parent = tmp_path / 'final_pgym_wt'
    parent.mkdir()

    # Legacy-only layout
    leg = parent / 'FINAL_p0'
    leg.mkdir()
    assert paths.resolve_family_dir(parent, 'FINAL_p0') == leg
    assert paths.resolve_family_dir(parent, 'esm-msr') == leg

    # Clean public Zenodo slug takes precedence when both exist
    pub = parent / 'esm-msr'
    pub.mkdir()
    assert paths.resolve_family_dir(parent, 'FINAL_p0') == pub
    assert paths.resolve_family_dir(parent, 'esm-msr') == pub

    # Bench resolver supports both checkpoints/<slug> and legacy final_checkpoints/FINAL_*
    bench_root = tmp_path / 'final_bench' / 'predictions'
    monkeypatch.setattr(paths, 'FINAL_BENCH', bench_root)

    leg_seed = bench_root / 's669' / 'final_checkpoints' / 'FINAL_p0' / 's1'
    leg_seed.mkdir(parents=True)
    assert paths.resolve_bench_family_dir('s669', 'FINAL_p0', 1) == leg_seed
    assert paths.resolve_bench_family_dir('s669', 'esm-msr', 1) == leg_seed

    pub_seed = bench_root / 's669' / 'checkpoints' / 'esm-msr' / 's1'
    pub_seed.mkdir(parents=True)
    assert paths.resolve_bench_family_dir('s669', 'FINAL_p0', 1) == pub_seed
    assert paths.resolve_bench_family_dir('s669', 'esm-msr', 1) == pub_seed

    # _resolve_data_file falls back to MSR_ROOT / 'data' when DATA_DIR lacks file
    empty_data = tmp_path / 'repo_data'
    msr_root = tmp_path / 'unpacked_zenodo'
    feat = msr_root / 'data' / 'features' / 'tsuboyama_all_subs_corrected_feats.csv'
    feat.parent.mkdir(parents=True)
    feat.write_text('x\n1\n')
    monkeypatch.setattr(paths, 'DATA_DIR', empty_data)
    monkeypatch.setattr(paths, 'MSR_ROOT', msr_root)
    assert paths._resolve_data_file('features/tsuboyama_all_subs_corrected_feats.csv') == feat


def test_mgnify_slim_7col_reader_joins_spine_metadata_and_labels(tmp_path, monkeypatch):
    runs = tmp_path / 'final_mgnify'
    cache = tmp_path / 'cache'
    cache.mkdir()

    # Full spine CSV under public slug 'esm-msr'
    spine_dir = runs / 'esm-msr' / 's1' / 'all'
    spine_dir.mkdir(parents=True)
    spine_df = pd.DataFrame({
        'uid': ['W1_A1G', 'W1_C2D', 'W1_A1G:C2D', 'W2_E3K'],
        'code_wt': ['W1', 'W1', 'W1', 'W2'],
        'mut_type': ['A1G', 'C2D', 'A1G:C2D', 'E3K'],
        'n_mut': [1, 1, 2, 1],
        'mgnify_split': ['test', 'test', 'test', 'test'],
        'has_all_singles': [True, True, True, True],
        'dG_wt': [3.0, 3.0, 3.0, 2.5],
        'dG_ML': [2.5, 2.0, 1.2, 2.7],
        'ddG_ML': [-0.5, -1.0, -1.8, 0.2],
        'dddG_ML': [np.nan, np.nan, -0.3, np.nan],
        'cens': [0, 0, 0, 0],
        'wt_lora_pred': [-0.4, -0.9, -1.3, 0.1],
        'mt_lora_pred': [-0.5, -1.0, -1.7, 0.2],
        'combined_pred': [-0.45, -0.95, -1.5, 0.15],
        'wt_lora_pred_additive': [-0.4, -0.9, -1.3, 0.1],
        'combined_pred_additive': [-0.45, -0.95, -1.4, 0.15],
    })
    spine_df.to_csv(spine_dir / 'predictions.csv.gz', index=False)

    # 7-column slim CSV under public slug 'esm-msr-small' (no summary.json, no MGNIFY_TABLE)
    slim_dir = runs / 'esm-msr-small' / 's1' / 'all'
    slim_dir.mkdir(parents=True)
    slim_df = pd.DataFrame({
        'uid': ['W1_A1G', 'W1_C2D', 'W1_A1G:C2D', 'W2_E3K'],
        'wt_lora_pred': [-0.3, -0.8, -1.1, 0.25],
        'mt_lora_pred': [-0.35, -0.85, -1.4, 0.3],
        'combined_pred': [-0.325, -0.825, -1.25, 0.275],
        'epi_pred': [-0.025, -0.025, -0.15, 0.025],
        'wt_lora_pred_additive': [-0.3, -0.8, -1.1, 0.25],
        'combined_pred_additive': [-0.325, -0.825, -1.15, 0.275],
    })
    slim_df.to_csv(slim_dir / 'predictions.csv.gz', index=False)

    cls_csv = tmp_path / 'classes.csv.gz'
    pd.DataFrame({'code_wt': ['W1', 'W2'], 'cls': ['none', 'low']}).to_csv(cls_csv, index=False)

    monkeypatch.setattr(mgnify, 'RUNS', runs)
    monkeypatch.setattr(mgnify, 'RUNS_BY_SIGMA', {1.0: runs})
    monkeypatch.setattr(mgnify, 'TABLE', tmp_path / 'missing_mgnify_mapped.csv')
    monkeypatch.setattr(mgnify, 'CACHE', cache)
    monkeypatch.setattr(mgnify, 'CLASSES', cls_csv)

    assert mgnify.finished_seeds('FINAL_p0_r2a4', run='all', sigma=1.0) == [1]
    assert mgnify.finished_seeds('esm-msr-small', run='all', sigma=1.0) == [1]

    fr = mgnify.load_mgnify('FINAL_p0_r2a4', run='all', seeds=[1], heldout=False, refresh=True)
    assert len(fr.spine) == 4
    assert list(fr.spine['code_wt']) == ['W1', 'W1', 'W1', 'W2']
    assert list(fr.spine['mut']) == ['A1G', 'C2D', 'A1G:C2D', 'E3K']
    assert list(fr.spine['cls']) == ['none', 'none', 'none', 'low']
    assert np.allclose(fr.preds['wt'][0], [-0.3, -0.8, -1.1, 0.25])
    assert np.allclose(fr.preds['comb'][0], [-0.325, -0.825, -1.25, 0.275])
    assert np.isfinite(fr.preds['comb~']).all()


def test_p06_clean_lambda_label_and_ctx_public_slug_resolution(tmp_path, monkeypatch):
    p06_src = (REPO_ROOT / 'analysis' / 'pipelines' / 'p06_epistasis_hierarchy.py').read_text()
    assert 'ESM-MSR (FINAL_p0' not in p06_src

    ctx_root = tmp_path / 'final_ctx'
    ctx_dir = ctx_root / 'predictions' / 'splits_oct06_capped-test' / 'checkpoints' / 'esm-msr' / 's1'
    ctx_dir.mkdir(parents=True)
    pd.DataFrame({
        'code': ['1ABC', '1ABC'],
        'mut_type': ['A1G', 'A1G:C2D'],
        'mt_lora_pred': [-0.5, -1.2],
    }).to_csv(ctx_dir / 'best.ckpt_sigma1.0_unmasked_predictions.csv', index=False)

    monkeypatch.setattr(p06, 'FINAL_CTX', ctx_root)
    sp = pd.DataFrame({'code': ['1ABC', '1ABC'], 'mut': ['A1G', 'A1G:C2D']})
    arr = p06._ctx_rev_for_seed(sp, 'test', 1)
    assert arr is not None
    assert np.allclose(arr, [-0.5, -1.2])
    assert p06._ctx_rev_for_seed(sp, 'test', 2) is None


def test_convert_lora_checkpoint_handles_special_prefixes_and_release_mode(tmp_path):
    script = REPO_ROOT / 'inference_scripts' / 'convert_lora_checkpoint.py'
    spec = importlib.util.spec_from_file_location('convert_lora_checkpoint', script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    clean_hp = mod.sanitise({
        'backbone': 'esmc_600m',
        'sequence_only': False,
        'resume_from_checkpoint': '/home/sareeves/ckpts/s1/best.ckpt',
        'wt_init_checkpoint': '/scratch/sareeves/s1/best.ckpt',
        'comet_api_key': 'secret',
        'custom_note': '/home/sreeves/foo',
        'lora_rank_wt': 2,
    })
    assert clean_hp == {'backbone': 'esmc_600m', 'sequence_only': True, 'lora_rank_wt': 2}

    # Build a synthetic checkpoint using peft_composed alias + mlp_head_fused + sigmoid_head + calibration_head_fused
    s1_dir = tmp_path / 's1'
    s1_dir.mkdir()
    w = torch.tensor([1.0, -2.5], dtype=torch.float32)
    sd = {
        'model.model.layer.weight': w,
        'model.peft_wt.layer.weight': w.clone(),
        'model.peft_composed.layer.weight': w.clone(),
        'model.peft_fused.layer.weight': w.clone(),
        'model.calibration_head_fused.scale': torch.tensor([1.1], dtype=torch.float32),
        'model.mlp_head_fused.0.weight': torch.ones((2, 2), dtype=torch.float32),
        'model.sigmoid_head.scale': torch.tensor([0.5], dtype=torch.float32),
    }
    ckpt = s1_dir / 'best.ckpt'
    torch.save({'state_dict': sd, 'epoch': 4}, ckpt)
    (s1_dir / 'hparams.yaml').write_text(yaml.safe_dump({
        'seed': 1,
        'experiment_name': 'FINAL_p0_test',
        'block_row_chunk': 20,
        'resume_from_checkpoint': '/home/sareeves/old.ckpt',
        'lora_rank_wt': 2,
    }))

    out_dir = tmp_path / 'out_release'
    sources = mod.convert(out_dir, [str(ckpt)], release=True)
    assert mod.check(out_dir, sources=sources)
    assert not (out_dir / 'conversion_sources.json').exists()
    written_hp = yaml.safe_load((out_dir / 'hparams.yaml').read_text())
    assert 'resume_from_checkpoint' not in written_hp
    assert 'experiment_name' not in written_hp
    assert 'block_row_chunk' not in written_hp
    assert written_hp['lora_rank_wt'] == 2


def test_release_metadata_and_no_hardcoded_home_paths():
    z = json.loads((REPO_ROOT / '.zenodo.json').read_text())
    assert z['upload_type'] == 'software'
    assert z['license'] == 'mit'
    assert '<' not in json.dumps(z)
    for creator in z['creators']:
        assert 'orcid' not in creator
    assert any(
        r['identifier'] == '10.5281/zenodo.21539277' and r['relation'] == 'compiles'
        for r in z['related_identifiers']
    )

    cff = yaml.safe_load((REPO_ROOT / 'CITATION.cff').read_text())
    assert str(cff['version']) == '0.4.0'
    import tomllib
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text())
    assert str(pyproject['project']['version']) == '0.4.0'
    families = {a['family-names'] for a in cff['authors']}
    assert {'Reeves', 'Kalyaanamoorthy'}.issubset(families)

    lora_readme = (REPO_ROOT / 'LoRA_models' / 'README.md').read_text()
    assert 'FINAL_p0' not in lora_readme
    assert 'sareeves96/esm-msr' in lora_readme

    checked_files = [
        REPO_ROOT / 'analysis/scripts/build_table_fig5_resources.py',
        REPO_ROOT / 'analysis/scripts/build_table_fig3d_pareto.py',
        REPO_ROOT / 'analysis/scripts/build_biochem_case_study_figures.py',
        REPO_ROOT / 'analysis/scripts/update_leakage_audit_unistab.py',
        REPO_ROOT / 'analysis/tobit_constants/estimate_constants.py',
        REPO_ROOT / 'analysis/scripts/pareto_thermo_vs_nonstab_pgym.py',
        REPO_ROOT / 'analysis/tests/test_biochem_case_study.py',
        REPO_ROOT / 'analysis/reference/unistab/pgym_scaling_probe.csv',
        REPO_ROOT / 'analysis/reference/unistab/pgym_scaling_summary.json',
        REPO_ROOT / 'analysis/reference/unistab/unistab_leakage_audit.csv',
    ]
    for fp in checked_files:
        assert fp.is_file(), f'Missing expected file: {fp}'
        txt = fp.read_text()
        assert '/home/sareeves' not in txt, f'Found /home/sareeves in {fp}'
        assert '/home/sreeves' not in txt, f'Found /home/sreeves in {fp}'

    # Repo-wide guard over tracked/non-gitignored code/scripts against hardcoded personal paths
    skip_rel = {
        'analysis/tests/test_zenodo_portability.py',
        'inference_scripts/convert_lora_checkpoint.py',
        'analysis/scripts/export_source_data.py',
    }
    forbidden = ('/home/sareeves', '/home/sreeves', 'esm-msr-devel', '/mnt/g/')
    code_roots = (
        'src', 'analysis', 'inference_scripts', 'training_scripts',
        'preprocessing', 'scripts', '_assets', 'ChimeraX-ESM_MSR',
    )
    candidate_files = _iter_portability_code_files(REPO_ROOT, code_roots)
    assert candidate_files, 'Expected at least one code/script file to audit'
    for fp in candidate_files:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        if rel in skip_rel or rel.startswith('analysis/results/'):
            continue
        txt = fp.read_text(encoding='utf-8', errors='ignore')
        for needle in forbidden:
            assert needle not in txt, f'Found hardcoded {needle!r} in {rel}'


def _iter_portability_code_files(repo_root: Path, code_roots: tuple[str, ...]) -> list[Path]:
    """Enumerate .py/.sh files for portability auditing, skipping gitignored paths and analysis/results/.

    Uses ``git ls-files --cached --others --exclude-standard`` when ``.git`` is present (respecting
    ``.gitignore`` in primary checkouts that hold local reviewer scratch scripts) and falls back to
    filesystem traversal skipping ``analysis/results/`` in non-git unpacks (e.g. Zenodo archives).
    """
    if (repo_root / '.git').exists():
        try:
            proc = subprocess.run(
                ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '--', *code_roots],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            files: list[Path] = []
            for rel in proc.stdout.splitlines():
                if not rel or rel.startswith('analysis/results/'):
                    continue
                fp = repo_root / rel
                if fp.is_file() and fp.suffix in ('.py', '.sh'):
                    files.append(fp)
            return sorted(set(files))
        except (OSError, subprocess.SubprocessError):
            pass

    files = []
    for root_name in code_roots:
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        for fp in sorted(root_dir.rglob('*')):
            if not fp.is_file() or fp.suffix not in ('.py', '.sh'):
                continue
            rel = fp.relative_to(repo_root).as_posix()
            if rel.startswith('analysis/results/'):
                continue
            files.append(fp)
    return files


def test_portability_guard_skips_analysis_results_and_gitignored(tmp_path):
    # Non-git fallback (Zenodo unpack): skips analysis/results/ while auditing tracked code dirs
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'clean.py').write_text('x = 1\n')
    scratch = tmp_path / 'analysis' / 'results' / '00_for_reviewers' / 'scratch.py'
    scratch.parent.mkdir(parents=True)
    scratch.write_text('path = "/home/sareeves/tmp"\n')

    found = _iter_portability_code_files(tmp_path, ('src', 'analysis'))
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ['src/clean.py']

    # Git checkout: respects .gitignore (skipping ignored scratch scripts) while keeping tracked files
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    (tmp_path / '.gitignore').write_text('/analysis/results/00_for_reviewers/\n/scripts/local_scratch.py\n')
    ignored_script = tmp_path / 'scripts' / 'local_scratch.py'
    ignored_script.parent.mkdir(parents=True)
    ignored_script.write_text('path = "/home/sareeves/local"\n')
    tracked_script = tmp_path / 'scripts' / 'tracked.py'
    tracked_script.write_text('y = 2\n')
    subprocess.run(['git', 'add', 'src/clean.py', 'scripts/tracked.py', '.gitignore'], cwd=tmp_path, check=True)

    found_git = _iter_portability_code_files(tmp_path, ('src', 'analysis', 'scripts'))
    assert [p.relative_to(tmp_path).as_posix() for p in found_git] == ['scripts/tracked.py', 'src/clean.py']


def test_optional_dms3_absent_guards_in_p01_p05_p06_and_external(tmp_path, monkeypatch):
    empty_tasks = tmp_path / 'empty_tasks'
    empty_tasks.mkdir()
    monkeypatch.setattr(p01, 'TASKS', empty_tasks)
    monkeypatch.setattr(external, 'TASKS', empty_tasks)
    monkeypatch.setattr(p05, 'TASKS', empty_tasks)
    monkeypatch.setattr(p06, 'TASKS', empty_tasks)

    assert p01._available_dms3() == []
    empty_boot = {'point': {}, 'reps': {}, 'keys': {}}
    empty_core = pd.DataFrame(columns=['kind', 'dataset', 'model', 'rho', 'lo', 'hi'])
    df_dms = p01.run_dms3(empty_boot, empty_core, B=10)
    assert df_dms.empty
    assert list(df_dms.columns) == ['column', 'model', 'key', 'rho', 'lo', 'hi']

    # Also verify _build_dms3_table handles empty dms_list cleanly
    t, c, df_t = p01._build_dms3_table(['ESM-MSR'], {}, {}, {}, dms_list=[])
    assert t == {} and c == {} and df_t.empty


def test_no_hardcoded_legacy_final_checkpoints_path_joins():
    """Ensure analysis scripts resolve public Zenodo slugs via resolve_family_dir/resolve_bench_family_dir."""
    import re
    legacy_pat = re.compile(r"/\s*['\"]final_checkpoints['\"]|/\s*['\"]FINAL_p0|['\"]FINAL_p0['\"]\s*/|final_checkpoints/")
    allowed = {
        'analysis/msr_analysis/paths.py',
        'analysis/tests/test_zenodo_portability.py',
    }
    offenders: list[str] = []
    for fp in _iter_portability_code_files(REPO_ROOT, ('analysis',)):
        rel = fp.relative_to(REPO_ROOT).as_posix()
        if rel in allowed:
            continue
        for lineno, line in enumerate(fp.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            st = line.strip()
            if st.startswith('#') or st.startswith('"') or st.startswith("'"):
                continue
            if legacy_pat.search(line):
                offenders.append(f'{rel}:{lineno}: {st[:120]}')
    assert not offenders, 'Hardcoded legacy checkpoint path joins found:\n' + '\n'.join(offenders)

