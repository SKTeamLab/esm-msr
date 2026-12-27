"""Benchmark evaluation driver for ESM-MSR across external, MegaScale, Domainome, MGnify, and ProteinGym datasets.

Supports dual-view (WT + MT), WT-only (``--skip_reverse``), zero-shot (``--sigma 0``),
masked/unmasked scoring, automatic GPU batch sizing, resource tracking, and batch-size table
calibration.
"""
import numpy as np
import pandas as pd
import os
import sys
import torch
from tqdm import tqdm
import argparse
import time
import json
import logging

from pathlib import Path

# this repository's src/, ahead of any other installed copy of esm_msr
_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from huggingface_hub import login, get_token

from esm_msr import stats, utils, models, inference, preprocess_megascale, auto_batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resource_tracker
sys.path.insert(0, str(Path(__file__).resolve().parent / 'baselines'))
import batching
import calibration

import warnings
warnings.filterwarnings('ignore')

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "preprocessed"
MODEL_DIR = REPO_ROOT / "LoRA_models"

class _Plan:
    """The batch policy of one run (baselines/batching.py): `for_dataset(name, default)` is (batch_size, sizer) for a dataset.

      --batch_mode table  the calibrated size of the dataset from ``--batch_table``; `auto` entries (ProteinGym) get the
                          dynamic sizer; --batch_size overrides the table
      --batch_mode auto   (or the older --auto_batch_size) the dynamic sizer of esm_msr/auto_batch.py everywhere
      --batch_mode fixed  --batch_size for every block
      unset               the historical sizes (`default`), the sizer only with --auto_batch_size
    --batch_size or --auto_batch_max caps the dynamic sizer in auto mode."""

    def __init__(self, args, model, log=print):
        self.args, self.model, self.log = args, model, log
        self.mode = args.batch_mode or ('auto' if args.auto_batch_size else None)
        self.bt = batching.Batching(args, model='esm_msr', log=log) if self.mode == 'table' else None
        self._sizer = None

    @property
    def label(self):
        """What a protein's resource row calls a batch size that is not the sizer's."""
        return 'table' if self.mode == 'table' else 'fixed'

    @property
    def sizer(self):
        if self._sizer is None:
            self._sizer = auto_batch.AutoBatchSizer(
                device=next(self.model.parameters()).device, headroom=self.args.auto_batch_headroom, log=self.log,
                max_batch=self.args.auto_batch_max or (self.args.batch_size if self.mode == 'auto' else None))
        return self._sizer

    def for_dataset(self, dataset, default):
        a = self.args
        if self.mode == 'table' and a.batch_size is None:
            self.bt.dataset = dataset
            entry = self.bt.table_entry()
            return (default, self.sizer) if entry == 'auto' else (int(entry), None)
        if self.mode == 'auto':
            return default, self.sizer
        if self.mode in ('fixed', 'table') and a.batch_size:
            return a.batch_size, None
        return default, None


def _batch_note(sizer, n_before, fixed, label='fixed'):
    """What the batch policy did for one protein, for its resource row (label: 'table' when the size came from the table)."""
    if sizer is None:
        return {'batch_mode': label, 'batch_max': fixed}
    reps = sizer.reports[n_before:]
    return {'batch_mode': 'auto', 'batch_max': max([r.max_batch for r in reps], default=0),
            'n_chunks': sum(len(r.ladder) for r in reps), 'batch_ooms': sum(r.ooms for r in reps)}


def _remap_structure_paths(series: pd.Series, local_structures_dir: str) -> pd.Series:
    """Resolve recorded PDB paths against ``local_structures_dir`` for legacy or relative prefixes."""
    target = str(local_structures_dir).rstrip('/\\')

    def _fix(p):
        if not isinstance(p, str):
            return p
        marker = '/data/structures/'
        if marker in p:
            return target + '/' + p.split(marker, 1)[1]
        if p.startswith('data/structures/'):
            return target + '/' + p[len('data/structures/'):]
        return p if os.path.exists(p) else os.path.join(target, os.path.basename(p))

    return series.map(_fix)


def _resolve_tsuboyama_dir() -> Path:
    """Return the MegaScale / Tsuboyama data directory (``$ESM_MSR_TSUBOYAMA_DIR`` or ``data/tsuboyama``)."""
    env_dir = os.environ.get('ESM_MSR_TSUBOYAMA_DIR', '').strip()
    return Path(env_dir) if env_dir else (REPO_ROOT / 'data' / 'tsuboyama')


def timed_call(func, *args, **kwargs):
    """Call ``func(*args, **kwargs)`` and return ``(result, elapsed_seconds)``."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def _mask_strategy_tag(ms) -> str:
    """Format a mask strategy (string, dict, or None) into a concise filename tag."""
    if ms is None:
        return "unmasked"
    if isinstance(ms, dict):
        w = ms.get('wt') or 'unmasked'
        m = ms.get('mt') or 'unmasked'
        return str(w) if w == m else f"wt-{w}_mt-{m}"
    return str(ms)

def safe_spearman(df, col1, col2):
    """Safely computes spearman correlation, returning NaN if insufficient valid data."""
    valid_df = df[[col1, col2]].dropna()
    if len(valid_df) < 2:
        return float('nan')
    return valid_df.corr('spearman').iloc[0, 1]

def safe_ndcg(df, col1, col2, top_n=None, threshold=None):
    """Safely computes NDCG, returning NaN if insufficient valid data."""
    valid_df = df[[col1, col2]].dropna()
    if len(valid_df) < 2:
        return float('nan')
    preds = valid_df[col1].to_numpy().reshape(1, -1)
    truths = valid_df[col2].to_numpy().reshape(1, -1)
    ndcg_val, model_hits_at_k, ideal_hits_at_k, total_hits_in_pool = stats.compute_ndcg_flexible(preds, truths, top_n=top_n, threshold=threshold)
    return ndcg_val

def update_stats(stats_df, row_name, res_df, true_col, pred_col, epi_true_col='dddG_ML', epi_pred_col=None, time_val=None):
    """Helper to cleanly extract subset metrics for a specific predictive branch."""
    if pred_col not in res_df.columns:
        # Added explicit print to prevent silent failures
        print(f"Warning: Skipping stats update for '{row_name}'; column '{pred_col}' not found in predictions.")
        return stats_df
        
    stats_df.at[row_name, 'spearman_all'] = safe_spearman(res_df, true_col, pred_col)
    
    if 'mut_type' in res_df.columns:
        is_single = ~res_df['mut_type'].str.contains(':')
        is_double = res_df['mut_type'].str.contains(':')
        
        stats_df.at[row_name, 'spearman_singles'] = safe_spearman(res_df[is_single], true_col, pred_col)
        stats_df.at[row_name, 'n_singles'] = is_single.sum()
        
        stats_df.at[row_name, 'spearman_doubles'] = safe_spearman(res_df[is_double], true_col, pred_col)
        stats_df.at[row_name, 'n_doubles'] = is_double.sum()
    else:
        stats_df.at[row_name, 'spearman_singles'] = float('nan')
        stats_df.at[row_name, 'n_singles'] = 0
        stats_df.at[row_name, 'spearman_doubles'] = float('nan')
        stats_df.at[row_name, 'n_doubles'] = 0

    if epi_pred_col and epi_true_col in res_df.columns and epi_pred_col in res_df.columns:
        stats_df.at[row_name, 'spearman_doubles_epi'] = safe_spearman(res_df, epi_true_col, epi_pred_col)
    else:
        stats_df.at[row_name, 'spearman_doubles_epi'] = float('nan')

    stats_df.at[row_name, 'ndcg@96'] = safe_ndcg(res_df, pred_col, true_col, top_n=96)
    stats_df.at[row_name, 'ndcg>0'] = safe_ndcg(res_df, pred_col, true_col, threshold=0)
    
    if time_val is not None:
        stats_df.at[row_name, 'time'] = time_val
        
    return stats_df


def run_protein_gym(args, model, tracker=None, plan=None):
    """Run esm-msr over all (preprocessed) ProteinGym DMS benchmarks, through the loop every model shares
    (pgym_runner.run_protein_gym: per-DMS resumable output CSVs, incremental summary.csv, run.log).

    Each DMS is scored with infer_mutants (skip_additive default; dense by default, or masked via --mask_strategy
    independent/marginal) and correlated with DMS_score on combined_pred, or on wt_lora_pred with --skip_reverse.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pgym_runner
    if not args.pgym_dir:
        raise AssertionError("--pgym_dir is required with --protein_gym")
    pgym_dir = Path(args.pgym_dir).resolve()
    out_dir = Path(args.pgym_out).resolve() if args.pgym_out else (pgym_dir.parent / f"pgym_results_sigma{args.sigma}")
    # WT-only / additive-approximation mode (--skip_reverse): predict from the
    # WT adapter pass alone. combined_pred / mt_lora_pred are NaN by design in
    # that mode, so the benchmark scores wt_lora_pred instead of combined_pred.
    pred_col = "wt_lora_pred" if getattr(args, 'skip_reverse', False) else "combined_pred"
    log = pgym_runner.make_log(out_dir)
    tracker = tracker or resource_tracker.NullTracker()

    batch_map = None
    if args.batch_map:
        batch_map = json.load(open(args.batch_map))
    plan = plan or _Plan(args, model, log)
    pgym_bs, sizer = plan.for_dataset('proteingym', args.batch_size or 16)

    def score_fn(df):
        did = df["code"].iloc[0]   # pgym_preprocess.py sets code = DMS_id
        dms_batch = (batch_map or {}).get(did, pgym_bs)
        n_reports_before = len(sizer.reports) if sizer else 0
        t0 = time.time()
        try:
            df = inference.standardize_input_df(df, quiet=True)
            log(f"[PGYM] {did}: standardize n={len(df)} in {time.time()-t0:.1f}s")
            with tracker.scope('protein', did, n_rows=len(df)) as sc:
                res = inference.infer_mutants(
                    model=model, df=df, batch_size=dms_batch,
                    quiet=True, optimize_wt_pass=True,
                    skip_reverse=args.skip_reverse, mask_strategy=args.mask_strategy,
                    auto_batch=sizer
                )
                sc.note(**_batch_note(sizer, n_reports_before, dms_batch))
        finally:
            # Per-DMS L x vocab logits tensors and chunk buffers vary in size; return the caching allocator's hold on
            # freed blocks so VRAM stays flat across the full DMS sweep (otherwise the footprint grows monotonically
            # and the largest DMS can push the card past its limit).
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        assert len(res) == len(df), f"len(res)={len(res)} != len(df)={len(df)}"
        assert (res["mut_type_renumbered"].values == df["mut_type_renumbered"].values).all(), "row misalignment"
        b_used = (max(r.max_batch for r in sizer.reports[n_reports_before:]) if sizer else dms_batch)
        return res.reset_index(drop=True), {"b": b_used}

    tag = (f"sigma={args.sigma} ckpt={args.checkpoint} mt_pass_adapter={args.mt_pass_adapter} batch={pgym_bs}" +
           (f" batch_map={args.batch_map} ({len(batch_map)} entries)" if batch_map else "") +
           (f" auto_batch(headroom={args.auto_batch_headroom}, max={args.auto_batch_max})" if sizer else ""))
    pgym_runner.run_protein_gym(pgym_dir, out_dir, score_fn, pred_col=pred_col, dms=args.pgym_dms, tag=tag, log=log,
                                tracker=tracker)


def _mgnify_corr_row(sub: pd.DataFrame, true_col: str, pred_col: str, regime: str, subset_name: str) -> dict:
    from scipy.stats import pearsonr, spearmanr
    if true_col not in sub.columns or pred_col not in sub.columns:
        return {}
    valid = sub[[true_col, pred_col]].dropna()
    n = len(valid)
    if n < 2 or valid[true_col].nunique() < 2 or valid[pred_col].nunique() < 2:
        rho, pr = float('nan'), float('nan')
    else:
        rho = float(spearmanr(valid[pred_col], valid[true_col])[0])
        pr = float(pearsonr(valid[pred_col], valid[true_col])[0])
    if n > 0:
        err = valid[pred_col].to_numpy(dtype=float) - valid[true_col].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
    else:
        rmse, mae = float('nan'), float('nan')
    return {
        'regime': regime,
        'subset': subset_name,
        'true_col': true_col,
        'pred_col': pred_col,
        'n': int(n),
        'spearman_r': rho,
        'pearson_r': pr,
        'rmse': rmse,
        'mae': mae,
    }


def run_mgnify(args, model, tracker=None, plan=None, out_str=None, analysis_root=None):
    """Run ESM-MSR over the preprocessed MGnify Stability dataset (`data/mgnify/mgnify_mapped.csv`).

    Processes scaffolds in resumable shards of 2,000 scaffolds, retains all singles, doubles, and higher-order
    multi-mutants (regardless of whether constituent singles exist), and summarizes metrics on both in-range
    (`cens == 'default'` / legacy `0` in `[-1, 5]` kcal/mol) and all rows.
    """
    mgn_dir = Path(args.mgnify_dir).resolve()
    table_path = Path(args.mgnify_table).resolve() if args.mgnify_table else (mgn_dir / 'mgnify_mapped.csv')
    if not table_path.is_file():
        raise FileNotFoundError(f"MGnify input table not found at {table_path}. Run preprocessing/preprocess_mgnify.py first.")

    mask_tag = _mask_strategy_tag(args.mask_strategy)
    if args.mgnify_out:
        out_dir = Path(args.mgnify_out).resolve()
    else:
        base_analysis = Path(analysis_root) if analysis_root else (REPO_ROOT / 'analysis' / 'notebooks')
        ckpt_tag = out_str or (str(args.checkpoint) if args.checkpoint else 'zeroshot')
        out_dir = base_analysis / 'mgnify' / f"{ckpt_tag}_sigma{args.sigma}{'_skip_reverse' if args.skip_reverse else ''}_{mask_tag}"
    shards_out = out_dir / 'shards'
    shards_out.mkdir(parents=True, exist_ok=True)

    print(f"[MGNIFY] Loading {table_path} ...", flush=True)
    df = pd.read_csv(table_path, low_memory=False)
    if args.mgnify_splits and args.mgnify_splits.lower() != 'all':
        want_splits = {s.strip() for s in args.mgnify_splits.split(',') if s.strip()}
        split_col = 'mgnify_split' if 'mgnify_split' in df.columns else 'split'
        if split_col not in df.columns:
            raise AssertionError(f"--mgnify_splits requested but '{split_col}' column is absent from {table_path}")
        df = df[df[split_col].astype(str).isin(want_splits)].copy()

    if getattr(args, 'mgnify_sources', None) and args.mgnify_sources.lower() != 'all':
        want_sources = {s.strip() for s in args.mgnify_sources.split(',') if s.strip()}
        if 'source' not in df.columns:
            raise AssertionError(f"--mgnify_sources requested but 'source' column is absent from {table_path}")
        df = df[df['source'].astype(str).isin(want_sources)].copy()

    has_pdb = df['pdb_file'].notna() & (df['pdb_file'].astype(str).str.strip() != '')
    if not has_pdb.all():
        n_drop = int((~has_pdb).sum())
        print(f"[MGNIFY] Skipping {n_drop:,} rows with empty pdb_file (no 3D structure).", flush=True)
        df = df[has_pdb].copy()

    sub_opt = (args.mgnify_subsets or 'all').lower()
    if sub_opt != 'all':
        if 'n_mut' not in df.columns:
            df['n_mut'] = df['mut_type'].astype(str).str.count(':') + 1
        if sub_opt == 'singles':
            df = df[df['n_mut'] == 1].copy()
        elif sub_opt == 'doubles':
            df = df[df['n_mut'] == 2].copy()
        elif sub_opt == 'multis':
            df = df[df['n_mut'] >= 2].copy()
        elif sub_opt == 'gt2':
            df = df[df['n_mut'] >= 3].copy()
        else:
            raise ValueError(f"Unsupported --mgnify_subsets: {args.mgnify_subsets}")

    if df.empty:
        raise AssertionError("No MGnify rows remain after filtering.")

    if 'chain' not in df.columns:
        df['chain'] = 'A'
    if 'backbone_mutation' not in df.columns:
        df['backbone_mutation'] = ''
    df['backbone_mutation'] = df['backbone_mutation'].fillna('').astype(str)
    df['pdb_file'] = df['pdb_file'].astype(str).apply(
        lambda p: p if os.path.isabs(p) else str((mgn_dir / p).resolve())
    )
    unique_pdbs = df['pdb_file'].unique()
    existing_pdbs = {p for p in unique_pdbs if os.path.isfile(p)}
    if len(existing_pdbs) < len(unique_pdbs):
        missing_pdb_mask = ~df['pdb_file'].isin(existing_pdbs)
        n_miss_rows = int(missing_pdb_mask.sum())
        n_miss_pdbs = len(unique_pdbs) - len(existing_pdbs)
        print(
            f"[MGNIFY] Skipping {n_miss_rows:,} rows across {n_miss_pdbs:,} structures not yet on disk "
            f"({len(existing_pdbs):,}/{len(unique_pdbs):,} PDB files available).",
            flush=True,
        )
        df = df[~missing_pdb_mask].copy()
        if df.empty:
            raise AssertionError("No MGnify rows have an existing PDB file on disk after filtering.")

    group_cols = ['code', 'pdb_file', 'chain', 'backbone_mutation']
    grouped = list(df.groupby(group_cols, sort=False, dropna=False))
    if args.max_proteins and args.max_proteins > 0:
        grouped = grouped[:args.max_proteins]

    n_scaffolds = len(grouped)
    n_rows_total = sum(len(g) for _, g in grouped)
    print(f"[MGNIFY] Scoring {n_rows_total:,} variants across {n_scaffolds:,} scaffolds -> {out_dir}", flush=True)

    tracker = tracker or resource_tracker.NullTracker()
    plan = plan or _Plan(args, model)
    if plan.mode == 'table' and args.batch_size is None:
        table_map = (plan.bt.table or {}).get('esm_msr', {})
        if 'mgnify' in table_map:
            mgn_bs, sizer = plan.for_dataset('mgnify', 32)
        else:
            mgn_bs, sizer = 32, plan.sizer
    else:
        mgn_bs, sizer = plan.for_dataset('mgnify', args.batch_size or 32)

    shard_size = max(1, int(args.mgnify_shard_size))
    shard_paths = []
    ds_scope = tracker.scope('dataset', 'mgnify', n_rows=n_rows_total)
    ds_scope.__enter__()
    try:
        use_cross_scaffold = (
            not bool(getattr(args, 'no_cross_scaffold_batch', False))
            and n_scaffolds >= 8
        )
        if use_cross_scaffold:
            from esm_msr import batched_mgnify
            shard_paths = batched_mgnify.run_mgnify_shards_batched(
                model=model,
                grouped=grouped,
                shards_out=shards_out,
                shard_size=shard_size,
                skip_additive=args.skip_additive,
                skip_reverse=args.skip_reverse,
                batch_size=None,
                num_pdb_workers=6,
                mask_strategy=args.mask_strategy,
            )
        else:
            for s_start in range(0, n_scaffolds, shard_size):
                shard_idx = s_start // shard_size
                shard_csv = shards_out / f"shard_{shard_idx:05d}.csv"
                shard_paths.append(shard_csv)
                if shard_csv.is_file():
                    print(f"[MGNIFY] Shard {shard_idx} exists ({shard_csv.name}), skipping.", flush=True)
                    continue

                chunk_groups = grouped[s_start : s_start + shard_size]
                shard_rows = sum(len(g) for _, g in chunk_groups)
                shard_results = []
                with tracker.scope('shard', f'shard_{shard_idx:05d}', n_rows=shard_rows) as sc:
                    n_rep_before = len(sizer.reports) if sizer else 0
                    for (code, _pdb, _chain, bb_mut), grp in tqdm(
                        chunk_groups, desc=f"MGnify shard {shard_idx}", leave=False
                    ):
                        _L = int(len(str(grp['wt_seq'].iloc[0]))) if 'wt_seq' in grp.columns else None
                        with tracker.scope('protein', code if not bb_mut else f'{code}_{bb_mut}', n_rows=len(grp), seq_len=_L):   # per-scaffold cost for the resource report
                            bb_arg = bb_mut if bb_mut else None
                            has_pre_cols = (
                                'mut_type_renumbered' in grp.columns
                                and 'mut_type_pdb' in grp.columns
                                and grp['mut_type_renumbered'].notna().all()
                                and grp['mut_type_pdb'].notna().all()
                            )
                            input_data = grp if has_pre_cols else inference.standardize_input_df(
                                grp, backbone_mutation=bb_arg, quiet=True
                            )
                            pred_df = inference.infer_mutants(
                                model=model,
                                df=input_data,
                                batch_size=mgn_bs,
                                backbone_mutation=bb_arg,
                                quiet=True,
                                optimize_wt_pass=True,
                                skip_additive=args.skip_additive,
                                skip_reverse=args.skip_reverse,
                                mask_strategy=args.mask_strategy,
                                auto_batch=sizer,
                            )
                            assert len(pred_df) == len(grp), f"Length mismatch on {code}: {len(pred_df)} != {len(grp)}"
                            assert (pred_df['mut_type_renumbered'].values == input_data['mut_type_renumbered'].values).all(), (
                                f"Row alignment mismatch on {code}"
                            )
                            extra_cols = [c for c in pred_df.columns if c not in grp.columns]
                            merged = pd.concat(
                                [grp.reset_index(drop=True), pred_df[extra_cols].reset_index(drop=True)], axis=1
                            )
                            shard_results.append(merged)
                    sc.note(**_batch_note(sizer, n_rep_before, mgn_bs, plan.label))

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                shard_df = pd.concat(shard_results, axis=0, ignore_index=True)
                tmp_shard = shard_csv.with_name(shard_csv.name + '.tmp')
                shard_df.to_csv(tmp_shard, index=False)
                tmp_shard.replace(shard_csv)
    finally:
        ds_scope.__exit__(None, None, None)

    res_df = pd.concat([pd.read_csv(p, low_memory=False) for p in shard_paths], axis=0, ignore_index=True)
    pred_out_gz = out_dir / 'predictions.csv.gz'
    tmp_gz = out_dir / 'predictions.csv.gz.tmp'
    res_df.to_csv(tmp_gz, index=False, compression='gzip')
    tmp_gz.replace(pred_out_gz)

    if 'n_mut' not in res_df.columns:
        res_df['n_mut'] = res_df['mut_type_renumbered'].astype(str).str.count(':') + 1
    if 'has_all_singles' not in res_df.columns:
        res_df['has_all_singles'] = res_df['dddG_ML'].notna() if 'dddG_ML' in res_df.columns else False

    if 'cens' in res_df.columns:
        in_range_mask = res_df['cens'].isin([0, '0', 'default'])
    elif 'in_range_1_5' in res_df.columns:
        in_range_mask = res_df['in_range_1_5'].astype(bool)
    else:
        in_range_mask = pd.Series(True, index=res_df.index)

    pred_cols = ['wt_lora_pred']
    if not args.skip_reverse:
        pred_cols.extend(['mt_lora_pred', 'combined_pred'])

    subsets = {
        'all': pd.Series(True, index=res_df.index),
        'singles': res_df['n_mut'] == 1,
        'doubles': res_df['n_mut'] == 2,
        'higher_order': res_df['n_mut'] >= 3,
        'all_multis': res_df['n_mut'] >= 2,
        'multis_with_singles': (res_df['n_mut'] >= 2) & res_df['has_all_singles'].astype(bool),
        'multis_without_singles': (res_df['n_mut'] >= 2) & ~res_df['has_all_singles'].astype(bool),
    }

    stats_rows = []
    for regime_name, rmask in [('in_range_1_5', in_range_mask), ('all_rows', pd.Series(True, index=res_df.index))]:
        for sub_name, smask in subsets.items():
            sub = res_df.loc[rmask & smask]
            if sub.empty:
                continue
            for pcol in pred_cols:
                row = _mgnify_corr_row(sub, 'ddG_ML', pcol, regime_name, sub_name)
                if row:
                    stats_rows.append(row)
        if 'dddG_ML' in res_df.columns and res_df['dddG_ML'].notna().any():
            epi_sub = res_df.loc[rmask & (res_df['n_mut'] >= 2) & res_df['dddG_ML'].notna()]
            if not epi_sub.empty:
                for ep_col in (['wt_lora_dddg_pred'] if args.skip_reverse else ['wt_lora_dddg_pred', 'mt_lora_dddg_pred', 'combined_dddg_pred']):
                    row = _mgnify_corr_row(epi_sub, 'dddG_ML', ep_col, regime_name, 'epistasis_dddG')
                    if row:
                        stats_rows.append(row)

    # Per-split breakdown on in-range rows
    for sp_col in ('mgnify_split', 'wt_split'):
        if sp_col in res_df.columns:
            for sp_val, grp_sp in res_df.loc[in_range_mask].groupby(sp_col, dropna=False):
                for pcol in pred_cols:
                    row = _mgnify_corr_row(grp_sp, 'ddG_ML', pcol, f'in_range_{sp_col}', str(sp_val))
                    if row:
                        stats_rows.append(row)

    # Per-scaffold mean Spearman on scaffolds with >= 10 measured variants
    from scipy.stats import spearmanr
    per_scaf_rhos = {}
    in_df = res_df.loc[in_range_mask]
    _vc = in_df['code'].value_counts()
    in_ge10 = in_df[in_df['code'].isin(_vc[_vc >= 10].index)]
    for pcol in pred_cols:
        if pcol not in in_ge10.columns:
            continue
        rhos = []
        for _c, g_c in in_ge10.groupby('code'):
            v = g_c[['ddG_ML', pcol]].dropna()
            if len(v) >= 10 and v['ddG_ML'].nunique() >= 2 and v[pcol].nunique() >= 2:
                rhos.append(float(spearmanr(v[pcol], v['ddG_ML'])[0]))
        per_scaf_rhos[pcol] = {
            'n_scaffolds_ge10': len(rhos),
            'mean_spearman': float(np.mean(rhos)) if rhos else float('nan'),
            'median_spearman': float(np.median(rhos)) if rhos else float('nan'),
        }

    stats_df = pd.DataFrame(stats_rows)
    stats_csv = out_dir / 'stats.csv'
    stats_df.to_csv(stats_csv, index=False, float_format='%.6f')

    summary = {
        'table_path': str(table_path),
        'n_scaffolds': int(n_scaffolds),
        'n_rows': int(len(res_df)),
        'n_in_range': int(in_range_mask.sum()),
        'n_mut_counts': {str(k): int(v) for k, v in res_df['n_mut'].value_counts().sort_index().items()},
        'per_scaffold_ge10_in_range': per_scaf_rhos,
        'stats_csv': str(stats_csv),
        'predictions_csv_gz': str(pred_out_gz),
    }
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"[MGNIFY] Wrote {stats_csv} and {pred_out_gz} ({len(res_df):,} rows)", flush=True)

def calibrate_batch_sizes(args, model, plan):
    """--calibrate_batch_sizes: the batch the dynamic sizer settles on for the heaviest proteins of every dataset
    (baselines/calibration.py), written to args.calibrate_batch_sizes. ProteinGym stays dynamic in the table."""
    from benchmark_rows import library_sequence
    only = calibration.parse_only(args.calibration_datasets)
    sets = {name: structs for name, (structs, _) in calibration.rows_structures(only).items()}
    want = [x for x in ('val', 'test') if only is None or f'tsuboyama_{x}' in only]
    if want and args.split:
        tsu = _resolve_tsuboyama_dir()
        ds = preprocess_megascale.MegaScaleDatasetPreprocessor(
            data_file=str(tsu / 'Tsuboyama2023_Dataset2_Dataset3_20230416.csv'), af_model_folder=str(tsu / 'AlphaFold_model_PDBs'))
        ds.create_training_splits(str(REPO_ROOT / 'data' / f'{args.split}.pkl'), -1)
        for sc in want:
            df = ds.split_dfs[sc]
            df = df[df['mut_structure'].fillna('-') == '-']
            structs = []
            for code in df['code_wt'].unique():
                seq, pdb = library_sequence(df.loc[df['code_wt'] == code], '-')
                pdb = _remap_structure_paths(pd.Series([pdb]), args.local_path_to_structures).iloc[0]
                structs.append({'pdb_file': pdb, 'code': code, 'chain': 'A', 'seq': seq})
            sets[f'tsuboyama_{sc}'] = structs

    def run_one(struct, muts):
        df = pd.DataFrame({'pdb_file': struct['pdb_file'], 'code': struct['code'], 'chain': struct['chain'],
                           'mut_type_renumbered': muts, 'mutant': muts, 'DMS_score': 0.0})
        df = inference.standardize_input_df(df, quiet=True)
        sizer = plan.sizer
        n0 = len(sizer.reports)
        inference.infer_mutants(model=model, df=df, batch_size=16, quiet=True, optimize_wt_pass=True, skip_reverse=args.skip_reverse,
                                mask_strategy=args.mask_strategy, auto_batch=sizer)
        torch.cuda.empty_cache()
        reps = sizer.reports[n0:]
        return calibration.worst([{'batch_max': r.max_batch, 'n_items': r.n_items, 'batch_ooms': r.ooms} for r in reps]
                                 or [{'batch_max': 0}])

    sizes, detail = calibration.calibrate(sets, run_one, k=args.calibration_k, cap=args.calibration_cap, max_cap=args.calibration_max_cap)
    calibration.save_entries(args.calibrate_batch_sizes, {'esm_msr': sizes}, {'esm_msr': detail},
                             calibration.gpu_meta(args.auto_batch_headroom, args.dtype, args.calibration_k, args.calibration_cap))


def main_(args):
    """Load the configured ESM-MSR model and run requested benchmark evaluation suites."""
    if args.calibrate_batch_sizes:          # the sizer decides; nothing is tracked or benchmarked
        args.batch_mode, args.no_resource_tracking = 'auto', True

    has_manual_cal = any(
        getattr(args, k, None) is not None
        for k in ('cal_scale_wt', 'cal_bias_wt', 'cal_scale_mt', 'cal_bias_mt')
    )
    if getattr(args, 'zero_shot', False):
        if args.checkpoint:
            raise AssertionError(
                "--zero_shot cannot be combined with --checkpoint. "
                "Omit --zero_shot and pass --sigma 0.0 to run a checkpoint zero-LoRA control."
            )
        if has_manual_cal:
            raise AssertionError("--zero_shot disables calibration heads and cannot be combined with --cal_* overrides.")
        if (getattr(args, 'lora_alpha_wt', None) is not None and float(args.lora_alpha_wt) != 0.0) or (
            getattr(args, 'lora_alpha_mt', None) is not None and float(args.lora_alpha_mt) != 0.0
        ):
            raise AssertionError("--zero_shot requires zero LoRA alpha (omit --lora_alpha_wt/--lora_alpha_mt or set to 0).")
        args.sigma = 0.0

    CHECKPOINT_STR = str(args.checkpoint) if args.checkpoint else "zeroshot"
    # a --max_proteins subset must never share a file name with a real run (analysis/notebooks/{predictions,stats,resources})
    OUT_STR = CHECKPOINT_STR + (f"_smoke{args.max_proteins}" if args.max_proteins else "")
    ANALYSIS = Path(args.analysis_root) if args.analysis_root else REPO_ROOT / 'analysis' / 'notebooks'      # where predictions/, stats/ and resources/ go

    print('\n\n\n\n\n')
    print(f"Running Inference for Checkpoint: {CHECKPOINT_STR}")
    print('\n\n\n\n\n')

    os.makedirs('tmp', exist_ok=True)

    if CHECKPOINT_STR != 'zeroshot':
        if str(args.checkpoint).strip().lower().startswith("hf://"):
            from esm_msr.downloads import resolve_checkpoint_spec
            resolved_ckpt = resolve_checkpoint_spec(
                args.checkpoint,
                local_models_root=str(MODEL_DIR),
                token=getattr(args, 'hf_token', None),
            )
        else:
            resolved_ckpt = os.path.abspath(args.checkpoint) if os.path.isfile(args.checkpoint) else str(MODEL_DIR / args.checkpoint)
        hparams_path = os.path.join(os.path.dirname(resolved_ckpt), 'hparams.yaml')
        parsed_config = inference.parse_hparams_to_lora_config(
            hparams_path,
            sigma=args.sigma,
            lora_alpha_wt=getattr(args, 'lora_alpha_wt', None),
            lora_alpha_mt=getattr(args, 'lora_alpha_mt', None),
        )
        adapter_mode = parsed_config.get('adapter_mode', 'dual')
        lora_mode = parsed_config.get('lora_mode', 'ensemble')
        checkpoint_cal = parsed_config.get('calibration')
        ckpt_mask_strategy = parsed_config.get('mask_strategy')
        native_cond_for_mt = bool(parsed_config.get('native_cond_for_mt', False))
        mask_native_cond_struct = bool(parsed_config.get('mask_native_cond_struct', False))
        fused_antisymmetric = bool(parsed_config.get('fused_antisymmetric', False))
        ckpt_plddt_mode = parsed_config.get('plddt_mode', 'one' if parsed_config.get('default_plddt_one', False) else 'zero')
        ckpt_sequence_only = bool(parsed_config.get('sequence_only', False))
        ckpt_disable_calibration = bool(parsed_config.get('disable_calibration', False))
        ckpt_backbone = models.resolve_backbone(parsed_config.get('backbone', models.DEFAULT_BACKBONE))
        ckpt_mlp_head = bool(parsed_config.get('mlp_head', False))
        ckpt_mlp_hidden_dim = int(parsed_config.get('mlp_hidden_dim', 512))
        ckpt_mlp_raw_output = bool(parsed_config.get('mlp_raw_output', False))
        ckpt_mlp_antisym_diff = bool(parsed_config.get('mlp_antisym_diff', False))
        ckpt_freeze_backbone = bool(parsed_config.get('freeze_backbone', False))
        ckpt_residual_mt_lora = bool(parsed_config.get('residual_mt_lora', False))

        lora_config = {
            'wt_config': parsed_config['wt_config'],
            'mt_config': parsed_config['mt_config']
        }
    
    else:
        resolved_ckpt = None
        adapter_mode = 'dual'
        lora_mode = 'ensemble'
        checkpoint_cal = None
        ckpt_mask_strategy = None
        native_cond_for_mt = False
        mask_native_cond_struct = False
        fused_antisymmetric = False
        ckpt_plddt_mode = 'one' if getattr(args, 'zero_shot', False) else 'zero'
        ckpt_sequence_only = False
        ckpt_disable_calibration = bool(getattr(args, 'zero_shot', False))
        ckpt_backbone = models.DEFAULT_BACKBONE
        ckpt_mlp_head = False
        ckpt_mlp_hidden_dim = 512
        ckpt_mlp_raw_output = False
        ckpt_mlp_antisym_diff = False
        ckpt_freeze_backbone = False
        ckpt_residual_mt_lora = False
        lora_config = inference.build_zeroshot_lora_config(seed=args.seed)

    args.mask_strategy = inference.resolve_effective_mask_strategy(
        ckpt_mask_strategy,
        mask_strategy=args.mask_strategy,
        mask_strategy_wt=getattr(args, 'mask_strategy_wt', None),
        mask_strategy_mt=getattr(args, 'mask_strategy_mt', None),
        zero_shot=bool(getattr(args, 'zero_shot', False)),
    )
    if args.mask_strategy is not None:
        print(f"[MODEL] effective mask_strategy: {args.mask_strategy}")

    if args.plddt_mode is not None:
        eff_plddt_mode = args.plddt_mode
    elif args.default_plddt_one is not None:
        eff_plddt_mode = 'one' if args.default_plddt_one else 'zero'
    else:
        eff_plddt_mode = ckpt_plddt_mode
    eff_backbone = models.resolve_backbone(args.backbone if getattr(args, 'backbone', None) is not None else ckpt_backbone)
    if args.checkpoint and getattr(args, 'backbone', None) is not None and eff_backbone != ckpt_backbone:
        raise AssertionError(
            f"Requested --backbone '{eff_backbone}' does not match checkpoint hparams backbone '{ckpt_backbone}'."
        )
    eff_sequence_only = (ckpt_sequence_only if args.sequence_only is None else bool(args.sequence_only)) or models.is_esmc_backbone(eff_backbone)
    eff_disable_calibration = bool(args.disable_calibration) or ckpt_disable_calibration
    if eff_disable_calibration and has_manual_cal:
        raise AssertionError(
            "Manual calibration overrides (--cal_scale_wt/--cal_bias_wt/--cal_scale_mt/--cal_bias_mt) "
            "cannot be combined with --disable_calibration."
        )
    model_dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    eff_sigma = 0.0 if CHECKPOINT_STR == 'zeroshot' else float(args.sigma)
    eff_alpha_wt = lora_config['wt_config'].get('lora_alpha') if isinstance(lora_config.get('wt_config'), dict) else None
    eff_alpha_mt = lora_config['mt_config'].get('lora_alpha') if isinstance(lora_config.get('mt_config'), dict) else None
    print(f"[MODEL] backbone = {eff_backbone}, inference dtype = {args.dtype} ({model_dtype}), adapter_mode = {adapter_mode}, alpha_wt = {eff_alpha_wt}, alpha_mt = {eff_alpha_mt}, plddt_mode = {eff_plddt_mode}, sequence_only = {eff_sequence_only}, disable_calibration = {eff_disable_calibration}, mlp_head = {ckpt_mlp_head}, mlp_raw_output = {ckpt_mlp_raw_output}, freeze_backbone = {ckpt_freeze_backbone}, residual_mt_lora = {ckpt_residual_mt_lora}")
    for _wmsg in inference.warn_sigma_zero_settings(
        sigma=eff_sigma,
        disable_calibration=eff_disable_calibration,
        plddt_mode=eff_plddt_mode,
        has_checkpoint=bool(args.checkpoint),
        sequence_only=eff_sequence_only,
        backbone=eff_backbone,
        lora_alpha_wt=eff_alpha_wt,
        lora_alpha_mt=eff_alpha_mt,
        mask_strategy=args.mask_strategy,
    ):
        print(f"[WARNING] {_wmsg}")
    # Resource tracking (on by default, --no_resource_tracking to skip): per-dataset and per-protein wall time, CPU, RAM,
    # VRAM and I/O of the inference calls only; model loading and data handling are separate `stage` / dataset rows.
    tracker = resource_tracker.Tracker.from_args(
        args, label='esm_msr',
        default_dir=(Path(args.pgym_out).resolve() / 'resources' if getattr(args, 'protein_gym', False) and args.pgym_out
                     else ANALYSIS / 'resources' / f'{OUT_STR}_sigma{args.sigma}'),
        meta={'model': 'ESM-MSR', 'backbone': eff_backbone, 'checkpoint': CHECKPOINT_STR, 'sigma': args.sigma,
              'lora_alpha_wt': eff_alpha_wt, 'lora_alpha_mt': eff_alpha_mt, 'dtype': args.dtype,
              'precision_flag': args.precision, 'mask_strategy': str(args.mask_strategy),
              'skip_reverse': bool(args.skip_reverse),
              'plddt_mode': eff_plddt_mode,
              'default_plddt_one': (eff_plddt_mode == 'one'),
              'disable_calibration': eff_disable_calibration,
              'sequence_only': eff_sequence_only,
              'batch_mode': args.batch_mode or ('auto' if args.auto_batch_size else 'legacy'), 'batch_size_arg': args.batch_size,
              'auto_batch_headroom': args.auto_batch_headroom if (args.batch_mode in ('auto', 'table') or args.auto_batch_size) else None})
    _model_load = tracker.stage('model_load')
    _model_load.__enter__()
    cal = inference.resolve_calibration(checkpoint_cal, args.tie_mt_scale, args.per_mutation_bias)
    print(f"[MODEL] calibration: disabled={eff_disable_calibration} tie_mt_scale={cal['tie_mt_scale']} per_mutation_bias={cal['per_mutation_bias']}")
    target_device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    _vram_cap = os.environ.get('ESM_MSR_VRAM_FRACTION')
    if _vram_cap and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_vram_cap), device=torch.device(target_device))
        print(f"[GPU] Enforced per-process CUDA memory cap: {float(_vram_cap)*100:.0f}% on {target_device}", flush=True)
    model = models.MSRModel(
        lora_config=lora_config, shared_scale_init=1, shared_bias_init=0, adapter_mode=adapter_mode,
        lora_mode=lora_mode, model_dtype=model_dtype, inference_mode=True,
        plddt_mode=eff_plddt_mode,
        sequence_only=eff_sequence_only,
        tie_mt_scale=cal['tie_mt_scale'], per_mutation_bias=cal['per_mutation_bias'],
        native_cond_mt_input=native_cond_for_mt,
        mask_native_cond_struct=mask_native_cond_struct,
        fused_antisymmetric=fused_antisymmetric,
        epistasis_weight=args.epistasis_weight,
        disable_calibration=eff_disable_calibration,
        backbone=eff_backbone,
        mlp_head=ckpt_mlp_head,
        mlp_hidden_dim=ckpt_mlp_hidden_dim,
        mlp_raw_output=ckpt_mlp_raw_output,
        mlp_antisym_diff=ckpt_mlp_antisym_diff,
        freeze_backbone=ckpt_freeze_backbone,
        residual_mt_lora=ckpt_residual_mt_lora,
    ).to(target_device)

    # ---------------------------------------------------------
    # Robust Checkpoint Loading
    # ---------------------------------------------------------
    if args.checkpoint:
        load_wt_only = bool(args.skip_reverse or 'converged_wt' in os.path.basename(resolved_ckpt))
        model.load_lora_weights(resolved_ckpt, load_wt_only=load_wt_only)
    else:
        print('Zero shot mode!')

    if model.apply_calibration_overrides(
        scale_wt=getattr(args, 'cal_scale_wt', None),
        bias_wt=getattr(args, 'cal_bias_wt', None),
        scale_mt=getattr(args, 'cal_scale_mt', None),
        bias_mt=getattr(args, 'cal_bias_mt', None),
    ):
        print(
            f"[MODEL] manual calibration overrides applied: "
            f"WT(scale={getattr(args, 'cal_scale_wt', None)}, bias={getattr(args, 'cal_bias_wt', None)}) "
            f"MT(scale={getattr(args, 'cal_scale_mt', None)}, bias={getattr(args, 'cal_bias_mt', None)})"
        )

    if args.mt_pass_adapter == 'wt':
        # Straight swap: the MT pass (mutated sequence in, same LLR readout) runs the WT adapter and its calibration
        # head instead of the MT ones; the MT adapter is left unused. Everything else, combined_pred included, is unchanged.
        if adapter_mode != 'dual':
            raise AssertionError(f"--mt_pass_adapter wt needs a dual-adapter model, got adapter_mode={adapter_mode}")
        model.peft_mt = model.peft_wt
        model.calibration_head_mt = model.calibration_head_wt
        print('[MODEL] MT pass uses the WT adapter and WT calibration head (--mt_pass_adapter wt)')

    model.eval()
    _model_load.__exit__(None, None, None)
    plan = _Plan(args, model)
    if args.calibrate_batch_sizes:
        calibrate_batch_sizes(args, model, plan)
        tracker.close()
        return

    # =========================================================================
    # PROTEINGYM BENCHMARKS (all DMS, preprocessed inputs)
    # =========================================================================
    if getattr(args, 'protein_gym', False):
        try:
            run_protein_gym(args, model, tracker, plan)
        finally:
            tracker.close()
        return

    # =========================================================================
    # MGNIFY STABILITY BENCHMARK (preprocessed singles, doubles, multi-mutants)
    # =========================================================================
    if getattr(args, 'mgnify', False):
        try:
            run_mgnify(args, model, tracker, plan, out_str=OUT_STR, analysis_root=ANALYSIS)
        finally:
            tracker.close()
        return

    # =========================================================================
    # EXTERNAL BENCHMARKS
    # =========================================================================
    if not args.skip_external:
        external_test_dataloaders_names = ['s571', 's783', 's2648', 's8754', 's669', 's461', 'ssym', 'q3421', 'k3822', 'k2369', 'ptmul', 'ptmuld', 'm1261']
        if getattr(args, 'external_sets', None):
            wanted = {s.strip().lower() for s in args.external_sets.split(',') if s.strip()}
            external_test_dataloaders_names = [n for n in external_test_dataloaders_names if n.lower() in wanted]
        
        stats_wt = pd.DataFrame()
        stats_mt = pd.DataFrame()
        stats_cmb = pd.DataFrame()

        for name in external_test_dataloaders_names:
            print(f"Processing External Dataset: {name}")

            res_combined = []
            total_time = 0

            df_true = pd.read_csv(DATA_DIR / f"{name}_mapped.csv")
            df_true['pdb_file'] = _remap_structure_paths(df_true['pdb_file'], args.local_path_to_structures)
            if 'mut_type' in df_true.columns and 'ddG' in df_true.columns:
                df_true['mut_type'] = df_true['mut_type'].map(
                    lambda s: ':'.join(sorted(str(s).split(':'), key=lambda m: int(m[1:-1])))
                )
            elif name in ['s669', 's461', 'ssym', 'q3421', 'k3822', 'k2369', 's571', 's783', 's2648', 's8754']:
                df_true['position_pdb'] = df_true['position']
                df_true['position'] = df_true['seq_pos']
                df_true['mut_type'] = df_true['wild_type'] + df_true['position'].astype(int).astype(str) + df_true['mutation']
                if 'dTm' in df_true.columns:
                    df_true['ddG'] = df_true['dTm']
            else:
                df_true = utils.sort_mutations_by_position(df_true, 'mut_info_seq_pos', 'mut_type')
            df_true['id'] = df_true['code'].astype(str) + df_true['chain'].astype(str) + '_' + df_true['mut_type'].astype(str)
            df_true = df_true.set_index('id')
            if df_true['mut_type'].astype(str).str.contains(':').any():
                max_k = max(10, int(df_true['mut_type'].str.count(':').max()) + 1)
                df_true = utils.parse_multimutant_column(df_true, 'mut_type', max_mutations=max_k)

            if args.max_proteins:       # smoke subset: the first N structures of the set
                keep = list(dict.fromkeys(df_true['code']))[:args.max_proteins]
                df_true = df_true[df_true['code'].isin(keep)]
            _bs, _sz = plan.for_dataset(name, 1)
            _ds = tracker.scope('dataset', name, n_rows=len(df_true))
            _ds.__enter__()
            for (pdb, code, chain), data in tqdm(df_true.groupby(['pdb_file', 'code', 'chain'])):
                
                unique_data = data[~data.index.duplicated(keep='first')]
                
                input_data = inference.standardize_input_df(unique_data, quiet=True)
                with tracker.scope('protein', f'{code}{chain}', n_rows=len(input_data)) as sc:
                    _nb = len(_sz.reports) if _sz else 0
                    pred_df, t_inf = timed_call(
                        inference.infer_mutants,
                        model=model, df=input_data, batch_size=_bs, quiet=True, mask_strategy=args.mask_strategy,
                        optimize_wt_pass=True, skip_reverse=args.skip_reverse, auto_batch=_sz
                    )
                    sc.note(**_batch_note(_sz, _nb, _bs, plan.label))
                pred_df['id'] = code + chain + '_' + pred_df['mut_type_renumbered']
                pred_df = pred_df.set_index('id')

                overlap_cols = list(set(data.columns).intersection(set(pred_df.columns)))
                res_partial = data.join(pred_df.drop(overlap_cols, axis=1))

                res_combined.append(res_partial)
                total_time += t_inf

            _ds.__exit__(None, None, None)
            res_df = pd.concat(res_combined)
            mask_tag = _mask_strategy_tag(args.mask_strategy)

            out_path = str(ANALYSIS / f'predictions/{name if name!= "ptmul" else "PTMUL"}/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if args.skip_reverse else ""}_{mask_tag}_predictions.csv')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            res_df.to_csv(out_path)

            # Extract Metrics based on New Output Schema
            stats_wt = update_stats(stats_wt, name, res_df, 'ddG', 'wt_lora_pred', 'dddG', 'wt_lora_dddg_pred', total_time)
            
            if not args.skip_reverse:
                stats_mt = update_stats(stats_mt, name, res_df, 'ddG', 'mt_lora_pred', 'dddG', 'mt_lora_dddg_pred', total_time)
                stats_cmb = update_stats(stats_cmb, name, res_df, 'ddG', 'combined_pred', 'dddG', 'combined_dddg_pred', total_time)

            if 'ptmul' not in name:
                assert len(df_true) == len(res_df), f"Lost samples during join for {name}!"

            stats_base = str(ANALYSIS / f'stats/external/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if args.skip_reverse else ""}_{mask_tag}')
            os.makedirs(os.path.dirname(stats_base), exist_ok=True)
            stats_wt.to_csv(f'{stats_base}_WT_LoRA.csv', na_rep='', float_format='%.6f')
            
            if not args.skip_reverse:
                stats_mt.to_csv(f'{stats_base}_MT_LoRA.csv', na_rep='', float_format='%.6f')
                stats_cmb.to_csv(f'{stats_base}_Combined.csv', na_rep='', float_format='%.6f')

    # =========================================================================
    # TSUBOYAMA SPLITS
    # =========================================================================
    if args.split is not None and not args.skip_tsuboyama:
        split_file = REPO_ROOT / "data" / f"{args.split}.pkl"
        split_name = args.split

        # Resolve MegaScale table and AF2 models relative to REPO_ROOT (or $ESM_MSR_TSUBOYAMA_DIR).
        tsu = _resolve_tsuboyama_dir()
        # censor_range stays True so rows the assay only bounded ('<-1' / '>5') are predicted and flagged in `cens`.
        # They are excluded from the reported statistics below because their ddG_ML is a library constant bound rather than a measurement.
        ds = preprocess_megascale.MegaScaleDatasetPreprocessor(
            data_file=str(tsu / 'Tsuboyama2023_Dataset2_Dataset3_20230416.csv'),
            af_model_folder=str(tsu / 'AlphaFold_model_PDBs'))
        ds.create_training_splits(str(split_file), -1)

        if args.remove_spurs_homologs:
            ds.remove_homologs_from_scaffold(scaffold='train')
            ds.remove_homologs_from_scaffold(scaffold='val')

        for scaffold in ['validation', 'testing']:
            res_combined = []

            stats_wt = pd.DataFrame()
            stats_mt = pd.DataFrame()
            stats_cmb = pd.DataFrame()

            scaffold_ = {'validation': 'val', 'testing': 'test'}[scaffold]
            data_scaffold = ds.split_dfs[scaffold_]
            
            data_scaffold = utils.parse_multimutant_column(data_scaffold, 'mut_type')
            data_scaffold['id'] = data_scaffold['code'] + '_' + data_scaffold['mut_type']
            data_scaffold = data_scaffold.sort_values('id')

            time_per_code = {} # Track time per protein properly

            _bs, _sz = plan.for_dataset(f'tsuboyama_{scaffold_}', 16)
            _ds = tracker.scope('dataset', f'tsuboyama_{scaffold_}', n_rows=len(data_scaffold))
            _ds.__enter__()
            for code in tqdm(data_scaffold['code_wt'].unique()[:args.max_proteins or None]):
                df_true = data_scaffold.loc[data_scaffold['code_wt']==code].copy()
                df_true['pdb_file'] = _remap_structure_paths(df_true['pdb_file'], args.local_path_to_structures)
                assert len(df_true) > 0
                df_true['mut_structure'] = df_true['mut_structure'].fillna('-')

                t_total = 0

                for mut_structure, data in df_true.groupby('mut_structure'):
                    backbone_mutation = mut_structure if mut_structure != '-' else None

                    data = data.set_index('id')
                    data = utils.sum_individual_mutation_scores(data, 'ddG_ML', new_score_column='ddG_additive_ML')
                    data['dddG_ML'] = data['ddG_ML'] - data['ddG_additive_ML']

                    unique_data = data[~data.index.duplicated(keep='first')]
                    input_data = inference.standardize_input_df(unique_data, backbone_mutation=backbone_mutation, quiet=True)

                    # Unified Inference
                    with tracker.scope('protein', code if backbone_mutation is None else f'{code}_{backbone_mutation}',
                                       n_rows=len(input_data)) as sc:
                        _nb = len(_sz.reports) if _sz else 0
                        pred_df, t = timed_call(
                            inference.infer_mutants,
                            model=model, df=input_data, batch_size=_bs, backbone_mutation=backbone_mutation, quiet=True,
                            skip_additive=False, mask_strategy=args.mask_strategy, optimize_wt_pass=True,
                            skip_reverse=args.skip_reverse, auto_batch=_sz
                        )
                        sc.note(**_batch_note(_sz, _nb, _bs, plan.label))
                    pred_df['id'] = code + ('_' if backbone_mutation is None else '_' + str(backbone_mutation) + '_') + pred_df['mut_type_renumbered']
                    pred_df = pred_df.set_index('id')

                    overlap_cols = list(set(data.columns).intersection(set(pred_df.columns)))
                    res_partial = data.join(pred_df.drop(overlap_cols, axis=1))
                    res_combined.append(res_partial)
                    t_total += t
                
                time_per_code[code] = t_total # Store the accumulated time for this specific code

            _ds.__exit__(None, None, None)
            # Aggregate DataFrames
            res_df = pd.concat(res_combined)
            mask_tag = _mask_strategy_tag(args.mask_strategy)

            # File Operations
            out_path = str(ANALYSIS / f'predictions/{split_name}-{scaffold_}/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if args.skip_reverse else ""}_{mask_tag}_predictions.csv')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            res_df.to_csv(out_path)

            # Metrics -- on MEASURED rows only. A bounded row's ddG_ML is its library's bound ('<-1' / '>5'), not a
            # measurement, so scoring against it measures agreement with a library constant rather than with the
            # assay. The predictions CSV written above keeps every row, flagged in `cens`, so the bounded ones stay
            # available; they are only kept out of what gets reported.
            scored = res_df[res_df['cens'] == 0] if 'cens' in res_df.columns else res_df
            if len(scored) != len(res_df):
                logging.info(f"reported stats exclude {len(res_df) - len(scored)} bounded rows "
                             f"({int((res_df['cens'] < 0).sum())} '<-1', {int((res_df['cens'] > 0).sum())} '>5'); "
                             f"the predictions CSV keeps all {len(res_df)}")
            for code, group in scored.groupby('code_wt'):
                current_time = time_per_code.get(code, float('nan'))
                stats_wt = update_stats(stats_wt, code, group, 'ddG_ML', 'wt_lora_pred', 'dddG_ML', 'wt_lora_dddg_pred', current_time)
                if not args.skip_reverse:
                    stats_mt = update_stats(stats_mt, code, group, 'ddG_ML', 'mt_lora_pred', 'dddG_ML', 'mt_lora_dddg_pred', current_time)
                    stats_cmb = update_stats(stats_cmb, code, group, 'ddG_ML', 'combined_pred', 'dddG_ML', 'combined_dddg_pred', current_time)

            stats_base = str(ANALYSIS / f'stats/{split_name}-{scaffold_}/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if args.skip_reverse else ""}_{mask_tag}')
            os.makedirs(os.path.dirname(stats_base), exist_ok=True)
            
            stats_wt.to_csv(f'{stats_base}_WT_LoRA.csv', na_rep='', float_format='%.6f')
            stats_wt.mean(axis=0).to_csv(f'{stats_base}_WT_LoRA_avg.csv', na_rep='', float_format='%.6f')
            
            if not args.skip_reverse:
                stats_mt.to_csv(f'{stats_base}_MT_LoRA.csv', na_rep='', float_format='%.6f')
                stats_cmb.to_csv(f'{stats_base}_Combined.csv', na_rep='', float_format='%.6f')
                stats_mt.mean(axis=0).to_csv(f'{stats_base}_MT_LoRA_avg.csv', na_rep='', float_format='%.6f')
                stats_cmb.mean(axis=0).to_csv(f'{stats_base}_Combined_avg.csv', na_rep='', float_format='%.6f')

            torch.cuda.empty_cache()

    # =========================================================================
    # DMS DATASETS
    # =========================================================================
    if not args.skip_dms:
        prots = ['DLG4_HUMAN_Faure_2021_binding_domain', 'GRB2_HUMAN_Faure_2021_binding_domain', 'MYO_HUMAN_Kung_2025_display']
        mem_sizes = [4, 8, 1]
        
        assert len(prots) == len(mem_sizes), f"Length mismatch: {len(prots)} proteins vs {len(mem_sizes)} memory sizes."

        stats_wt = pd.DataFrame()
        stats_mt = pd.DataFrame()
        stats_cmb = pd.DataFrame()
        
        res_combined = []

        skip_dms_sets = [s for s in str(getattr(args, 'skip_dms_sets', '') or '').split(',') if s.strip()]
        for mem_size, prot in list(zip(mem_sizes, prots))[:args.max_proteins or None]:
            if any(s.strip() in prot for s in skip_dms_sets):
                print(f'Skipping DMS {prot} (--skip_dms_sets {args.skip_dms_sets})')
                continue
            batch_sz = mem_size * 32

            # Read from the repository's data/preprocessed copy so all 4-site GB1 singles and scorable doubles are intact.
            df_true = pd.read_csv(REPO_ROOT / 'data' / 'preprocessed' / f'{prot}.csv', low_memory=False)
            df_true['pdb_file'] = _remap_structure_paths(df_true['pdb_file'], args.local_path_to_structures)
            df_true['id'] = df_true['code'] + '_' + df_true['mut_info']
            df_true = df_true.set_index('id')
            
            has_doubles = len(df_true.loc[df_true['mut_info'].str.contains(':')]) > 0
            if has_doubles:
                df_true = utils.sum_individual_mutation_scores(df_true, 'ddG_ML', new_score_column='ddG_additive_ML')
                df_true['dddG_ML'] = df_true['ddG_ML'] - df_true['ddG_additive_ML']

            prot_name = '_'.join(prot.split('_')[:2])
            if prot_name == 'GB1_Wu':
                prot_name = 'GB1'

            unique_data = df_true[~df_true.index.duplicated(keep='first')]
            input_data = inference.standardize_input_df(unique_data, quiet=True)

            _bs, _sz = plan.for_dataset(prot, batch_sz)
            with tracker.scope('dataset', prot, n_rows=len(df_true)):
                with tracker.scope('protein', prot_name, n_rows=len(input_data)) as sc:
                    _nb = len(_sz.reports) if _sz else 0
                    pred_df, t_inf = timed_call(
                        inference.infer_mutants,
                        model=model, df=input_data, batch_size=_bs, quiet=False, skip_additive=False,
                        mask_strategy=args.mask_strategy, optimize_wt_pass=True,
                        skip_reverse=args.skip_reverse, auto_batch=_sz
                    )
                    sc.note(**_batch_note(_sz, _nb, _bs, plan.label))
            pred_df['id'] = prot_name + '_' + pred_df['mut_type_renumbered']
            pred_df = pred_df.set_index('id')

            overlap_cols = list(set(df_true.columns).intersection(set(pred_df.columns)))
            res = df_true.join(pred_df.drop(overlap_cols, axis=1))

            assert len(df_true) == len(res), f"Merge error on DMS {prot}"
            res_combined.append(res)
            mask_tag = _mask_strategy_tag(args.mask_strategy)

            out_path = str(ANALYSIS / f'predictions/{prot}/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if args.skip_reverse else ""}_{mask_tag}_predictions.csv')
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            res.to_csv(out_path)

            stats_wt = update_stats(stats_wt, prot, res, 'ddG_ML', 'wt_lora_pred', 'dddG_ML', 'wt_lora_dddg_pred', t_inf)
            if not args.skip_reverse:
                stats_mt = update_stats(stats_mt, prot, res, 'ddG_ML', 'mt_lora_pred', 'dddG_ML', 'mt_lora_dddg_pred', t_inf)
                stats_cmb = update_stats(stats_cmb, prot, res, 'ddG_ML', 'combined_pred', 'dddG_ML', 'combined_dddg_pred', t_inf)

            stats_base = str(ANALYSIS / f'stats/DMS/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if args.skip_reverse else ""}_{mask_tag}')
            os.makedirs(os.path.dirname(stats_base), exist_ok=True)

            stats_wt.to_csv(f'{stats_base}_WT_LoRA.csv', na_rep='', float_format='%.6f')
            
            if not args.skip_reverse:
                stats_mt.to_csv(f'{stats_base}_MT_LoRA.csv', na_rep='', float_format='%.6f')
                stats_cmb.to_csv(f'{stats_base}_Combined.csv', na_rep='', float_format='%.6f')

            torch.cuda.empty_cache()

    # =========================================================================
    # DOMAINOME DATASET
    # =========================================================================
    
    if not args.skip_domainome:
        path = os.environ.get('MSR_DOMAINOME_TABLE') or str(REPO_ROOT / 'data' / 'domainome1' / 'domainome_mapped_2026.csv')
        df = pd.read_csv(path)
        df['pdb_file'] = _remap_structure_paths(df['pdb_file'], args.local_path_to_structures)
        df['code'] = df['domain_ID'].apply(lambda x: x.replace('/', '_'))
        df['ddG_ML'] = df['scaled_fitness']
        df = df.dropna(subset=['pdb_file', 'position'])
        df = df[['code', 'mut_type', 'uniprot_ID', 'pdb_file', 'ddG_ML']]
        
        stats_wt = pd.DataFrame()
        stats_mt = pd.DataFrame()
        stats_cmb = pd.DataFrame()

        res_combined = []
        
        should_skip_reverse_dom = args.skip_reverse or args.skip_reverse_domainome

        _bs, _sz = plan.for_dataset('domainome', 32)
        _ds = tracker.scope('dataset', 'domainome', n_rows=len(df))
        _ds.__enter__()
        for prot in tqdm(df['code'].unique()[:args.max_proteins or None]):
            df_true = df.loc[df['code']==prot].copy()
            df_true['id'] = df_true['code'] + '_' + df_true['mut_type']
            df_true['chain'] = 'A'
            df_true = df_true.set_index('id')

            unique_data = df_true[~df_true.index.duplicated(keep='first')]
            input_data = inference.standardize_input_df(unique_data, quiet=True)

            with tracker.scope('protein', prot, n_rows=len(input_data)) as sc:
                _nb = len(_sz.reports) if _sz else 0
                pred_df, t_inf = timed_call(
                    inference.infer_mutants,
                    model=model, df=input_data, batch_size=_bs, quiet=True,
                    skip_reverse=should_skip_reverse_dom, mask_strategy=args.mask_strategy,
                    optimize_wt_pass=True, auto_batch=_sz
                )
                sc.note(**_batch_note(_sz, _nb, _bs, plan.label))
            pred_df['id'] = prot + '_' + pred_df['mut_type_renumbered']
            pred_df = pred_df.set_index('id')

            overlap_cols = list(set(df_true.columns).intersection(set(pred_df.columns)))
            res = df_true.join(pred_df.drop(overlap_cols, axis=1))

            assert len(df_true) == len(res)
            res_combined.append(res)

            stats_wt = update_stats(stats_wt, prot, res, 'ddG_ML', 'wt_lora_pred', time_val=t_inf)
            if not should_skip_reverse_dom:
                stats_mt = update_stats(stats_mt, prot, res, 'ddG_ML', 'mt_lora_pred', time_val=t_inf)
                stats_cmb = update_stats(stats_cmb, prot, res, 'ddG_ML', 'combined_pred', time_val=t_inf)

        _ds.__exit__(None, None, None)
        res_df = pd.concat(res_combined, axis=0)
        mask_tag = _mask_strategy_tag(args.mask_strategy)

        out_path = str(ANALYSIS / f'predictions/domainome/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if should_skip_reverse_dom else ""}_{mask_tag}_predictions.csv')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        res_df.to_csv(out_path)

        stats_base = str(ANALYSIS / f'stats/domainome/{OUT_STR}_sigma{args.sigma}{"_skip_additive" if args.skip_additive else ""}{"_skip_reverse" if should_skip_reverse_dom else ""}_{mask_tag}')
        os.makedirs(os.path.dirname(stats_base), exist_ok=True)

        stats_wt.to_csv(f'{stats_base}_WT_LoRA.csv', na_rep='', float_format='%.6f')
        stats_wt.mean(axis=0).to_csv(f'{stats_base}_WT_LoRA_avg.csv', na_rep='', float_format='%.6f')

        if not should_skip_reverse_dom:
            stats_mt.to_csv(f'{stats_base}_MT_LoRA.csv', na_rep='', float_format='%.6f')
            stats_cmb.to_csv(f'{stats_base}_Combined.csv', na_rep='', float_format='%.6f')
            
            stats_mt.mean(axis=0).to_csv(f'{stats_base}_MT_LoRA_avg.csv', na_rep='', float_format='%.6f')
            stats_cmb.mean(axis=0).to_csv(f'{stats_base}_Combined_avg.csv', na_rep='', float_format='%.6f')

        torch.cuda.empty_cache()

    tracker.close()


if __name__ == "__main__":
        parser = argparse.ArgumentParser()
        parser.add_argument('--checkpoint', type=str, required=False)
        parser.add_argument('--zero_shot', action='store_true',
                            help="Canonical zero-shot ESM3 preset: omits checkpoints (alpha=0), sets --mask_strategy independent, "
                                 "--plddt_mode one, and --disable_calibration.")
        parser.add_argument('--split', type=str)
        parser.add_argument('--seed', type=int, required=False, default=42)
        parser.add_argument('--sigma', '--lora_sigma', dest='sigma', type=float, required=False, default=1.0,
                            help="Tied LoRA alpha scaling factor sigma (σ). Multiplies both lora_alpha_wt and lora_alpha_mt. 1.0 = standard model; 0.0 = zero-LoRA control.")
        parser.add_argument('--lora_alpha_wt', type=float, default=None,
                            help="Direct override for WT LoRA alpha (replaces hparams lora_alpha_wt * sigma).")
        parser.add_argument('--lora_alpha_mt', type=float, default=None,
                            help="Direct override for MT LoRA alpha (replaces hparams lora_alpha_mt * sigma).")
        
        # Precision Argument
        parser.add_argument('--precision', type=str, default='bf16-mixed', choices=['16', '16-mixed', '32', 'bf16-mixed'])

        parser.add_argument('--local_cluster', action='store_true')
        parser.add_argument('--mask_strategy', type=str, choices=['none', 'marginal', 'independent'], default=None)
        parser.add_argument('--mask_strategy_wt', type=str, choices=['none', 'marginal', 'independent'], default=None)
        parser.add_argument('--mask_strategy_mt', type=str, choices=['none', 'marginal', 'independent'], default=None)
        parser.add_argument('--mask_structure_pos', action='store_true')
        parser.add_argument('--mask_coords_pos', action='store_true')
        parser.add_argument('--mask_coords', action='store_true')
        parser.add_argument('--regenerate_results', action='store_true')
        parser.add_argument('--skip_external', action='store_true')
        parser.add_argument('--external_sets', type=str, default=None, help='Optional comma-separated subset of external datasets (e.g. ptmul,ptmuld)')
        parser.add_argument('--skip_tsuboyama', action='store_true')
        parser.add_argument('--skip_ctx', action='store_true')
        parser.add_argument('--skip_dms', action='store_true')
        parser.add_argument('--skip_dms_sets', type=str, default='',
                            help="Comma-separated substrings of DMS set names to leave out of the DMS block (e.g. GB1: its 149,360 variants cost one forward each when unmasked); the other sets still run")
        parser.add_argument('--skip_functional', action='store_true')
        parser.add_argument('--skip_domainome', action='store_true')
        parser.add_argument('--skip_additive', action='store_true')
        parser.add_argument('--skip_reverse', action='store_true',
                            help='Skip the MT adapter pass and predict purely from the WT adapters. With --protein_gym, benchmarks score wt_lora_pred (the WT additive-approximation prediction) instead of combined_pred.')
        parser.add_argument('--skip_reverse_domainome', action='store_true')
        parser.add_argument('--mt_pass_adapter', type=str, choices=['mt', 'wt'], default='mt',
                            help='Adapter (with its calibration head) that runs the MT pass on the mutated sequence. wt: the WT adapter sees the mutant context; the MT adapter is unused.')
        parser.add_argument('--use_dora', action='store_true')
        
        parser.add_argument('--local_path_to_structures', type=str, default=str(REPO_ROOT / 'data' / 'structures'))
        parser.add_argument('--hf_token', type=str, default=None)
        parser.add_argument('--remove_spurs_homologs', action='store_true', help='Remove homologous sequences to SPURS training data from the Tsuboyama splits to test generalization to non-homologous sequences')

        # ProteinGym (all-DMS) benchmark mode
        parser.add_argument('--analysis_root', default=None,
                            help='directory for predictions/, stats/ and resources/ (default: <repo>/analysis/notebooks, where a real run '
                                 'of the same checkpoint would overwrite files of the same name)')
        parser.add_argument('--max_proteins', type=int, default=0,
                            help='Smoke test: only the first N proteins of every external set / Tsuboyama split / Domainome and the first N DMS assays (0 = all). Writes partial outputs: use a checkpoint path nobody else reads.')
        parser.add_argument('--protein_gym', action='store_true', help='Run esm-msr over all preprocessed ProteinGym DMS benchmarks and exit')
        parser.add_argument('--pgym_dir', type=str, default=None, help='Directory with per-DMS input CSVs + manifest.csv')
        parser.add_argument('--pgym_out', type=str, default=None, help='Output directory for ProteinGym results (per-DMS CSVs + summary.csv)')
        parser.add_argument('--pgym_dms', type=str, default='all', help="Comma-separated DMS ids, or 'all'")
        parser.add_argument('--mgnify', action='store_true', help='Run esm-msr over the preprocessed MGnify Stability dataset and exit')
        parser.add_argument('--mgnify_dir', type=str, default=str(REPO_ROOT / 'data' / 'mgnify'), help='Root directory containing mgnify_mapped.csv and structures/ (default: data/mgnify)')
        parser.add_argument('--mgnify_table', type=str, default=None, help='Optional MGnify CSV override (e.g. data/mgnify/mgnify_multis_only.csv)')
        parser.add_argument('--mgnify_out', type=str, default=None, help='Output directory for MGnify shard predictions, stats.csv, and summary.json')
        parser.add_argument('--mgnify_splits', type=str, default='all', help="Comma-separated MGnify split filter (e.g. 'test' or 'validation,validation_online,test'), or 'all'")
        parser.add_argument('--mgnify_sources', type=str, default='all', help="Comma-separated source filter (e.g. 'mgnify', 'rocklin_denovo'), or 'all'")
        parser.add_argument('--mgnify_subsets', type=str, default='all', choices=['all', 'singles', 'doubles', 'multis', 'gt2'], help='Filter MGnify rows by mutation order')
        parser.add_argument('--mgnify_shard_size', type=int, default=2000, help='Number of scaffolds per resumable MGnify output shard')
        parser.add_argument('--device', type=str, default=None, help="Torch device (default: 'cuda:0' if CUDA is available else 'cpu')")
        parser.add_argument('--batch_mode', choices=['table', 'auto', 'fixed'], default=None,
                            help="The batch policy shared by every baseline script (baselines/batching.py). auto: size each protein's batches dynamically against the GPU (= --auto_batch_size; --batch_size or --auto_batch_max caps it); fixed: --batch_size for every block. Unset: the historical per-block sizes (1 / 16 / mem_size*32 / 32 for external / Tsuboyama / DMS / Domainome, --batch_size for ProteinGym).")
        parser.add_argument('--batch_size', type=int, default=None, help='Inference batch size: ProteinGym (default 16) and, with --batch_mode fixed, every block; with --batch_mode auto a cap')
        parser.add_argument('--batch_map', type=str, default=None,
                            help='Optional JSON file {DMS_id: batch_size} for per-DMS batch sizing (e.g. max-fitting per length bin). DMS not in the map use --batch_size.')
        parser.add_argument('--batch_table', default=str(Path(__file__).resolve().parent / 'baselines' / 'batch_sizes_gpu4.json'),
                            help='--batch_mode table: the calibrated batch sizes (baselines/calibration.py)')
        calibration.add_calibration_args(parser)
        parser.add_argument('--auto_batch_size', action='store_true',
                            help='On-the-fly per-DMS batch sizing: start at 1, double while a measured memory model predicts the attempt fits (esm_msr/auto_batch.py). Overrides --batch_size/--batch_map.')
        parser.add_argument('--auto_batch_headroom', type=float, default=0.90,
                            help='VRAM fraction a predicted chunk peak may occupy when auto-batching (default 0.90)')
        parser.add_argument('--auto_batch_max', type=int, default=None,
                            help='Optional hard cap on the auto-batched batch size')
        parser.add_argument('--dtype', type=str, default='bf16', choices=['bf16', 'fp32'], help='Model inference dtype (bf16 = native/autocast, lower VRAM)')
        parser.add_argument('--tie_mt_scale', action=argparse.BooleanOptionalAction, default=None,
                            help="Share the WT calibration scale with the MT head. Default: the checkpoint's hparams "
                                 "(OFF when the key is missing, as for the released models).")
        parser.add_argument('--per_mutation_bias', action=argparse.BooleanOptionalAction, default=None,
                            help="Apply the calibration bias once per mutated position. Default: the checkpoint's "
                                 "hparams (ON when the key is missing: legacy models were trained with "
                                 "one bias per item, so this shifts their multi-mutants by (k - 1) * bias).")
        parser.add_argument('--disable_calibration', action='store_true',
                            help="Bypass affine calibration heads (return raw LLR sums). Recommended with --sigma 0 for true zero-shot ESM3 scoring.")
        parser.add_argument('--cal_scale_wt', type=float, default=None,
                            help="Optional manual WT calibration scale (> 0), overriding checkpoint weights.")
        parser.add_argument('--cal_bias_wt', type=float, default=None,
                            help="Optional manual WT calibration bias, overriding checkpoint weights.")
        parser.add_argument('--cal_scale_mt', type=float, default=None,
                            help="Optional manual MT calibration scale (> 0; detaches --tie_mt_scale), overriding checkpoint weights.")
        parser.add_argument('--cal_bias_mt', type=float, default=None,
                            help="Optional manual MT calibration bias, overriding checkpoint weights.")
        parser.add_argument('--epistasis_weight', type=float, default=0.5,
                            help="Blend weight lambda in (1 - lambda) * y_WT + lambda * y_MT (default 0.5).")
        parser.add_argument('--plddt_mode', type=str, default=None, choices=['zero', 'one', 'infer'],
                            help="pLDDT conditioning passed to ESM3: 'zero' (zeros), 'one' (1.0 on finite coords), "
                                 "or 'infer' (real pLDDTs normalized to [0, 1], falling back to 1.0 on crystal/unscored PDBs). "
                                 "Default: checkpoint hparams ('zero' when missing).")
        parser.add_argument('--default_plddt_one', action=argparse.BooleanOptionalAction, default=None,
                            help="Deprecated alias for --plddt_mode one (when True) / --plddt_mode zero (when False).")
        parser.add_argument('--backbone', type=str, default=None, choices=list(models.BACKBONE_CHOICES),
                            help="Pretrained ESM backbone ('esm3_sm_open_v0', 'esmc_600m', 'esmc_300m', 'esmc_6b'). "
                                 "Default: checkpoint hparams ('esm3_sm_open_v0' when missing).")
        parser.add_argument('--sequence_only', action=argparse.BooleanOptionalAction, default=None,
                            help="Opt-in sequence-only ablation: omit structure_coords, structure_tokens, and per_res_plddt. "
                                 "Default: the checkpoint's hparams (OFF when missing).")
        resource_tracker.add_tracking_args(parser)

        args, remaining_argv = parser.parse_known_args()
        current_remaining_argv = list(remaining_argv) 

        if current_remaining_argv:
            parser.error(f"unrecognized arguments: {' '.join(current_remaining_argv)}")

        if args.skip_external:
            print('Skipping benchmark datasets!')
        if args.skip_tsuboyama:
            print('Skipping MegaScale validation and testing datasets!')
        if args.skip_functional:
            print('Skipping double mutant DMS assays!')
        if args.skip_domainome:
            print('Skipping domainome VAMP assays!')
        if args.skip_reverse:
            print('Skipping all reverse mutational passes!')
        if args.mask_structure_pos or args.mask_coords_pos:
            print('Masking one or more inputs!')
        if not args.split:
            print('Warning! Not using any specific split file!')
        if args.split and 'mega' in args.split and not args.remove_spurs_homologs:
            print('Warning: not removing SPURS homologs')

        token = args.hf_token or get_token()

        if token:
            os.environ["HF_TOKEN"] = token  # auth for hub loads even if login() can't reach the API (offline/cache-only)
            try:
                login(token)
                print('Using token (login ok)')
            except Exception as _e:
                print(f'Using token (login skipped: {type(_e).__name__}); HF_TOKEN exported, using cache/offline')
        else:
            _bb = args.backbone
            if _bb is None and args.checkpoint:
                _ckpt = os.path.abspath(args.checkpoint) if os.path.isfile(args.checkpoint) else str(MODEL_DIR / args.checkpoint)
                _hp = os.path.join(os.path.dirname(_ckpt), 'hparams.yaml')
                if os.path.isfile(_hp):
                    _bb = inference.parse_hparams_to_lora_config(_hp).get('backbone')
            _bb = models.resolve_backbone(_bb)
            _rel = models.BACKBONE_WEIGHT_RELPATH[_bb]
            if (REPO_ROOT / _rel).is_file() or not models.is_esmc_backbone(_bb):
                os.environ['INFRA_PROVIDER'] = "1"
                os.chdir(REPO_ROOT)
                print(f'Using local model which should be located at {os.path.join(os.getcwd(), _rel)}')
            else:
                print(f'No HF token set; loading public {_bb} weights from HuggingFace cache/hub.')

        main_(args)