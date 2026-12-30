#!/usr/bin/env python3
"""Compute the canonical four-part sequence + structure homology holdout filter against
`mega_splits` train + validation (270 parent domains) for ALL external benchmarks:
  - External thermostability (all 13 datasets: 813 unique PDB_chain nodes)
  - ProteinGym (217 assays)
  - Domainome (522 domains)
  - Rocklin de novo (1,000 designs)
  - MGnify (all scorable >=10-variant scaffolds for exact 4-part filter, plus MMseqs2/Foldseek)

Four-part rule (identical to Homology-Restricted split construction & `tsuboyama_rule_flags.py`):
  1. MMseqs2 E-value <= 1e-3
  2. BLOSUM62 local-alignment identity > 0.40 (matches / shorter sequence length)
  3. Foldseek E-value <= 1e-3
  4. Foldseek TM-score > 0.70 (max of query and target TM-score)

Writes:
  - `analysis/results/00_supplementary_figs/source_data/_mega_splits_ext_holdout_flags.csv`
  - `analysis/results/00_supplementary_figs/source_data/_mega_splits_ext_node_flags.csv`

Usage:
    PYTHONPATH=src:analysis:. python analysis/scripts/build_mega_splits_holdout_flags.py --threads 12
"""
from __future__ import annotations

import argparse
import pickle
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audits.homology_and_splits.lib import FOLDSEEK_BIN, MMSEQS_BIN, OUT_DIR, WORK_DATA_DIR, repo_data
from msr_analysis.paths import DATA_DIR, FINAL_MGNIFY, TASKS, atomic_to_csv, resolve_family_dir, results_dir
from pipelines.p10_splits_and_leakage import resolve_homology_pairs_csv

E_MAX, ID_MAX, TM_MAX = 1e-3, 0.40, 0.70
WD = Path(OUT_DIR) / 'homology_filter'

_SEQ: dict[str, str] = {}
_ALIGNER = None


def _init_aligner() -> None:
    global _ALIGNER
    a = Align.PairwiseAligner()
    a.mode, a.open_gap_score, a.extend_gap_score = 'local', -10, -1
    a.substitution_matrix = Align.substitution_matrices.load('BLOSUM62')
    _ALIGNER = a


def _max_id_worker(args):
    key, tv_keys = args
    s1 = _SEQ[key]
    best = 0.0
    for t in tv_keys:
        s2 = _SEQ[t]
        if not s1 or not s2:
            continue
        try:
            aln = next(iter(_ALIGNER.align(s1, s2)))
        except StopIteration:
            continue
        m = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != '-') / min(len(s1), len(s2))
        if m > best:
            best = m
            if best > ID_MAX:
                # We still want exact max? Keep going or early-stop? Keep exact for audit clarity!
                pass
    return key, best


def _read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur = None
    buf = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if cur is not None:
                    seqs[cur] = ''.join(buf)
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur is not None:
            seqs[cur] = ''.join(buf)
    return seqs


def _scorable_mgnify_wts() -> set[str]:
    """Return all MGnify `code_wt` values that have >= 10 in-range variants (the scorable pool)."""
    p = resolve_family_dir(FINAL_MGNIFY, 'FINAL_p0_mega') / 's1' / 'all' / 'predictions.csv.gz'
    d = pd.read_csv(p, usecols=['code_wt', 'in_range_1_5'], low_memory=False)
    d = d[d['in_range_1_5'].astype(bool)]
    vc = d['code_wt'].astype(str).value_counts()
    return set(vc[vc >= 10].index)


def compute_ext_flags(tv: set[str]) -> pd.DataFrame:
    hp = pd.read_csv(resolve_homology_pairs_csv())
    m1 = hp['a'].isin(tv) & hp['b'].astype(str).str.startswith('test_')
    m2 = hp['b'].isin(tv) & hp['a'].astype(str).str.startswith('test_')
    sub = pd.concat([
        hp.loc[m1, ['b', 'seq_evalue', 'identity', 'struct_evalue', 'struct_tm_max']].rename(columns={'b': 'node'}),
        hp.loc[m2, ['a', 'seq_evalue', 'identity', 'struct_evalue', 'struct_tm_max']].rename(columns={'a': 'node'}),
    ], ignore_index=True)
    agg = sub.groupby('node', as_index=False).agg(
        min_evalue=('seq_evalue', 'min'),
        max_identity=('identity', 'max'),
        min_struct_evalue=('struct_evalue', 'min'),
        max_tm=('struct_tm_max', 'max'),
    )
    all_test = sorted({x for x in (set(hp['a'].astype(str)) | set(hp['b'].astype(str))) if x.startswith('test_')})
    df = pd.DataFrame({'node': all_test}).merge(agg, on='node', how='left')
    df['f_seq_e'] = df['min_evalue'].fillna(np.inf) <= E_MAX
    df['f_identity'] = df['max_identity'].fillna(0.0) > ID_MAX
    df['f_struct_e'] = df['min_struct_evalue'].fillna(np.inf) <= E_MAX
    df['f_tm'] = df['max_tm'].fillna(0.0) > TM_MAX
    df['homologous'] = df['f_seq_e'] | df['f_identity'] | df['f_struct_e'] | df['f_tm']
    df['reason'] = [
        ''.join(c for c, fl in zip('EIST', (f1, f2, f3, f4)) if fl)
        for f1, f2, f3, f4 in zip(df['f_seq_e'], df['f_identity'], df['f_struct_e'], df['f_tm'])
    ]
    return df


def compute_bench_flags(tv: set[str], threads: int = 12) -> pd.DataFrame:
    tv_lib = {'lib::' + x for x in tv}
    corpus_seqs = _read_fasta(WD / 'corpus.fa')
    bench_seqs = _read_fasta(WD / 'bench.fa')
    missing_tv = tv_lib - set(corpus_seqs)
    if missing_tv:
        raise RuntimeError(f'Missing {len(missing_tv)} mega_splits train+val domains in corpus.fa: {sorted(missing_tv)[:5]}')

    # Restrict MGnify to scorable (>=10 in-range variants) scaffolds + ALL PGym, Domainome, Rocklin
    scorable_mg = _scorable_mgnify_wts()
    target_bench_keys = [
        k for k in bench_seqs
        if not k.startswith('mgnify::') or k.split('::', 1)[1] in scorable_mg
    ]
    target_bench_set = set(target_bench_keys)
    print(f'[mega_holdout] Target bench items: {len(target_bench_keys):,} (incl. {len(scorable_mg):,} scorable MGnify WTs)')

    # 1. MMseqs2 forward (from cached mmseqs_fwd_v2.m8: bench -> corpus) + fresh reverse (mega_tv -> bench)
    best_me: dict[str, float] = {}
    mm_fwd = pd.read_csv(WD / 'mmseqs_fwd_v2.m8', sep='\t', names=['q', 't', 'f', 'aln', 'ql', 'tl', 'e', 'bits'])
    mm_fwd = mm_fwd[mm_fwd['t'].isin(tv_lib) & mm_fwd['q'].isin(target_bench_set)]
    for k, v in mm_fwd.groupby('q')['e'].min().items():
        best_me[k] = float(v)

    scale_mm = sum(len(corpus_seqs[k]) for k in corpus_seqs) / sum(len(bench_seqs[k]) for k in bench_seqs)
    if Path(MMSEQS_BIN).exists():
        with tempfile.TemporaryDirectory(prefix='mega_mm_rev_') as td:
            td_p = Path(td)
            tv_fa = td_p / 'mega_tv.fa'
            with open(tv_fa, 'w', encoding='utf-8') as fh:
                for k in sorted(tv_lib):
                    fh.write(f'>{k}\n{corpus_seqs[k]}\n')
            rev_m8 = td_p / 'mm_rev.m8'
            subprocess.run(
                [MMSEQS_BIN, 'easy-search', str(tv_fa), str(WD / 'bench.fa'), str(rev_m8), str(td_p / 'tmp'),
                 '-s', '7.5', '-e', '10.0', '--max-seqs', '10000', '--threads', str(threads),
                 '--format-output', 'query,target,fident,alnlen,qlen,tlen,evalue,bits'],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            mm_rev = pd.read_csv(rev_m8, sep='\t', names=['q', 't', 'f', 'aln', 'ql', 'tl', 'e', 'bits'])
            mm_rev = mm_rev[mm_rev['t'].isin(target_bench_set)]
            for k, v in (mm_rev['e'] * scale_mm).groupby(mm_rev['t']).min().items():
                best_me[k] = min(best_me.get(k, np.inf), float(v))
        print(f'[mega_holdout] MMseqs2 fwd+rev complete ({len(best_me):,} hits)')

    # 2. Foldseek forward (exhaustive bench -> corpus in foldseek_fwd_v2.m8, filtered to t in tv_lib)
    #    + fresh exhaustive reverse (270 mega_tv -> target_bench) for exact symmetry with tsuboyama_rule_flags.py
    best_fe: dict[str, float] = {}
    best_ft: dict[str, float] = {}
    for ch in pd.read_csv(WD / 'foldseek_fwd_v2.m8', sep='\t', names=['q', 't', 'e', 'qtm', 'ttm'], chunksize=2_000_000):
        ch['q'] = ch['q'].str.replace('__', '::', n=1, regex=False)
        ch['t'] = ch['t'].str.replace('__', '::', n=1, regex=False)
        ch = ch[ch['t'].isin(tv_lib) & ch['q'].isin(target_bench_set)]
        if len(ch) == 0:
            continue
        ch['tm'] = ch[['qtm', 'ttm']].max(axis=1)
        for k, v in ch.groupby('q')['e'].min().items():
            best_fe[k] = min(best_fe.get(k, np.inf), float(v))
        for k, v in ch.groupby('q')['tm'].max().items():
            best_ft[k] = max(best_ft.get(k, 0.0), float(v))
    print(f'[mega_holdout] Foldseek exhaustive fwd complete ({len(best_fe):,} hits)')

    if Path(FOLDSEEK_BIN).exists():
        corpus_pdb_dir = WD / 'structs_corpus'
        bench_pdb_dir = WD / 'structs_bench'
        with tempfile.TemporaryDirectory(prefix='mega_fs_rev_') as td:
            td_p = Path(td)
            q_dir = td_p / 'q_tv'
            t_dir = td_p / 't_bench'
            q_dir.mkdir()
            t_dir.mkdir()
            missing_q, missing_t = 0, 0
            for k in sorted(tv_lib):
                src_p = corpus_pdb_dir / (k.replace('::', '__') + '.pdb')
                if src_p.exists():
                    (q_dir / src_p.name).symlink_to(src_p.resolve())
                else:
                    missing_q += 1
            t_res_total = 0
            for k in sorted(target_bench_keys):
                src_p = bench_pdb_dir / (k.replace('::', '__') + '.pdb')
                if src_p.exists():
                    (t_dir / src_p.name).symlink_to(src_p.resolve())
                    t_res_total += len(bench_seqs[k])
                else:
                    missing_t += 1
            if missing_q or missing_t:
                print(f'[mega_holdout] WARN: missing PDBs for Foldseek rev: q={missing_q}, t={missing_t}')
            rev_fs_m8 = td_p / 'foldseek_rev.m8'
            subprocess.run(
                [FOLDSEEK_BIN, 'easy-search', str(q_dir), str(t_dir), str(rev_fs_m8), str(td_p / 'tmp'),
                 '--exhaustive-search', '1', '-e', '10', '--threads', str(threads),
                 '--format-output', 'query,target,evalue,qtmscore,ttmscore'],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            scale_fs = sum(len(corpus_seqs[k]) for k in corpus_seqs) / max(1, t_res_total)
            n_rev_rows = 0
            for ch in pd.read_csv(rev_fs_m8, sep='\t', names=['q', 't', 'e', 'qtm', 'ttm'], chunksize=2_000_000):
                ch['q'] = ch['q'].str.replace('__', '::', n=1, regex=False)
                ch['t'] = ch['t'].str.replace('__', '::', n=1, regex=False)
                ch = ch[ch['t'].isin(target_bench_set)]
                if len(ch) == 0:
                    continue
                n_rev_rows += len(ch)
                ch['e_scaled'] = ch['e'] * scale_fs
                ch['tm'] = ch[['qtm', 'ttm']].max(axis=1)
                for k, v in ch.groupby('t')['e_scaled'].min().items():
                    best_fe[k] = min(best_fe.get(k, np.inf), float(v))
                for k, v in ch.groupby('t')['tm'].max().items():
                    best_ft[k] = max(best_ft.get(k, 0.0), float(v))
        print(f'[mega_holdout] Foldseek exhaustive rev complete ({n_rev_rows:,} pairs; scale={scale_fs:.5f})')
    else:
        raise RuntimeError(f'FOLDSEEK_BIN not found: {FOLDSEEK_BIN}')

    # 3. Exact BLOSUM62 local identity (matches / shorter chain) against all 270 mega_tv domains
    #    Skip items already flagged by E, S, or T? Wait: only ~7,800 items total; computing exact max identity
    #    for items not yet flagged takes < 8 seconds, and even for all 7,800 takes ~15 seconds!
    #    Let's compute exact identity for all PGym, Domainome, Rocklin, and unflagged MGnify scorable WTs!
    need_id = [
        k for k in target_bench_keys
        if (not k.startswith('mgnify::')) or (
            best_me.get(k, np.inf) > E_MAX
            and best_fe.get(k, np.inf) > E_MAX
            and best_ft.get(k, 0.0) <= TM_MAX
        )
    ]
    print(f'[mega_holdout] Computing exact BLOSUM62 local identity for {len(need_id):,} items vs {len(tv_lib)} train+val domains...')
    _SEQ.clear()
    for k in tv_lib:
        _SEQ[k] = corpus_seqs[k]
    for k in need_id:
        _SEQ[k] = bench_seqs[k]
    tv_list = sorted(tv_lib)
    with Pool(threads, initializer=_init_aligner) as pool:
        best_id = dict(pool.imap(_max_id_worker, [(k, tv_list) for k in need_id], chunksize=100))

    rows = []
    for k in sorted(target_bench_keys):
        ds, iid = k.split('::', 1)
        se = best_me.get(k, np.inf)
        idv = best_id.get(k, np.nan)
        ste = best_fe.get(k, np.inf)
        tm = best_ft.get(k, 0.0)
        f1 = bool(se <= E_MAX)
        f2 = bool(np.isfinite(idv) and idv > ID_MAX)
        f3 = bool(ste <= E_MAX)
        f4 = bool(tm > TM_MAX)
        why = ''.join(c for c, fl in zip('EIST', (f1, f2, f3, f4)) if fl)
        rows.append(dict(
            dataset=ds, item_id=iid, homologous=bool(why), reason=why,
            min_evalue=se if np.isfinite(se) else np.nan,
            max_identity=round(idv, 4) if np.isfinite(idv) else np.nan,
            min_struct_evalue=ste if np.isfinite(ste) else np.nan,
            max_tm=round(tm, 4),
            f_seq_e=f1, f_identity=f2, f_struct_e=f3, f_tm=f4,
        ))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=12)
    args = ap.parse_args()

    with open(DATA_DIR / 'mega_splits.pkl', 'rb') as fh:
        ms = pickle.load(fh)
    tv = set(str(s).replace('.pdb', '') for s in list(ms['train']) + list(ms['val']))
    print(f'[mega_holdout] Canonical mega_splits train ({len(ms["train"])}) + val ({len(ms["val"])}) = {len(tv)} unique domains')

    src_dir = results_dir('supplementary_figs') / 'source_data'
    src_dir.mkdir(parents=True, exist_ok=True)

    df_ext = compute_ext_flags(tv)
    atomic_to_csv(df_ext, src_dir / '_mega_splits_ext_node_flags.csv', index=False)

    df_bench = compute_bench_flags(tv, threads=args.threads)
    atomic_to_csv(df_bench, src_dir / '_mega_splits_ext_holdout_flags.csv', index=False)

    print('\n=== Summary of Canonical mega_splits (train + val) 4-part Holdout ===')
    for ds, g in df_bench.groupby('dataset'):
        print(
            f'  {ds:16s}: total={len(g):6d}  homologous={int(g.homologous.sum()):5d} ({g.homologous.mean()*100:5.1f}%)  '
            f'kept={int((~g.homologous).sum()):6d}  (E={int(g.f_seq_e.sum())} I={int(g.f_identity.sum())} S={int(g.f_struct_e.sum())} T={int(g.f_tm.sum())})'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
