#!/usr/bin/env python3
"""Complete Canonical MegaScale (mega_splits) data-leakage audit.

Audits:
  1. Every training inventory (`esm_msr_capped`, `esm_msr_mega`, `esmtherm`, `ifum`,
     `esm3dg_mgnify`, `geoddg_s8754`, `ddgemb_s2450`, `ddmut`, `rosetta_beta_nov16`)
     against `tsuboyama_mega_val` (39,252 rows) and `tsuboyama_mega_test` (53,981 rows).
  2. `esm_msr_mega` (`mega_splits['train']`, 239 domains; `mega_splits['val']`, 31 domains)
     against ALL Table S7 benchmarks (`tsu_capped_val/test`, 13 external sets,
     `domainome` all-522 & HR-heldout-436, `PG avg` all-217 & HR-heldout-176,
     `mgnify` all & HR-heldout, `rocklin` all & HR-heldout).

Uses exact same MMseqs2 + Foldseek + sequence-pair thresholds as
`analysis/audits/homology_and_splits/oct2026_leak_audit/` (`lib.classify_hits`).

Outputs:
  - `analysis/results/00_supplementary_figs/source_data/_canonical_megascale_leak_audit.csv`
"""
from __future__ import annotations

import collections
import hashlib
import os
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / 'src'), str(_REPO_ROOT / 'analysis'), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audits.homology_and_splits.lib import (
    LEAK_ROOT,
    MMSEQS_BIN,
    OUT_DIR,
    REPO_ROOT,
    WORK_DATA_DIR,
    apply_mutations,
    check_against_seq,
    classify_hits,
    data_file,
    expand_lib_pids,
    load_testsets,
    make_canon,
    norm_wt_name,
    parse_mut_str,
    repo_data,
)
from msr_analysis.data import load_frame
from msr_analysis.paths import DATA_DIR, atomic_to_csv, results_dir

ROCKLIN2017 = re.compile(r'^(HHH|EHEE|HEEH|EEHEE)_rd[1-4]_')
PREP_DIR = os.path.join(REPO_ROOT, 'data', 'preprocessed')


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _fmt_frac(x: int, n: int) -> str:
    v = x / max(n, 1)
    if v == 0:
        return '.000'
    if v < 0.001:
        return '<.001'
    if v < 0.01:
        return f'{v:.3f}'.lstrip('0')
    if v >= 0.995:
        return '1'
    return f'{v:.2f}'.lstrip('0')


def _code_for(n: int, exact: int, constituent: int, P: int, H: int, h: int, V: int = 0,
              D: int = 0, bad: int = 0, unverified_m: bool = False) -> str:
    if n <= 0:
        return 'n.a.'
    parts: list[str] = []
    mk = 'M?' if unverified_m else 'M'
    for k, v in ((mk, exact), ('m', constituent), ('P', P)):
        if v > 0:
            parts.append(k + _fmt_frac(v, n))
    for k, v in (('H', H), ('h', h)):
        if v > 0:
            parts.append(k + _fmt_frac(v, n))
    if V > 0:
        vk = 'V?' if unverified_m else 'V'
        parts.append(vk if V >= n else vk + _fmt_frac(V, n))
    if D:
        parts.append('D')
    if bad:
        parts.append('#')
    return ' '.join(parts) if parts else '---'


def _has_overlap_for_bold(n: int, exact: int, constituent: int, P: int, H: int, D: int = 0, bad: int = 0) -> bool:
    if bad or D:
        return True
    if n <= 0:
        return False
    return (exact + constituent + P + H) / n >= 0.005


def _load_mega_testsets(lib: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for split_name, ds_key in (('val', 'tsuboyama_mega_val'), ('test', 'tsuboyama_mega_test')):
        fr = load_frame(ds_key)
        sp = fr.spine
        rows = []
        for idx_row, (rid, code, mut) in enumerate(zip(sp['id'], sp['code'], sp['mut'])):
            code_s = str(code)
            pid = f'lib:{code_s}'
            seq = str(lib.at[code_s, 'wt_seq']) if code_s in lib.index else ''
            muts = parse_mut_str(mut)
            if muts is None:
                m_str = ''
                n_sub = 0
            else:
                m_str = ';'.join(f'{w}{p}{m}' for w, p, m in sorted(muts, key=lambda x: x[1]))
                n_sub = len(muts)
            rows.append((ds_key, pid, seq, m_str, n_sub, str(rid)))
        out[ds_key] = pd.DataFrame(rows, columns=['dataset', 'pid', 'seq', 'mutation', 'n_sub', 'row_id'])
    return out


def _mutant_seq(seq: str, mutstr: str) -> str | None:
    muts = parse_mut_str(mutstr)
    if not muts or not seq or not check_against_seq(seq, muts)[0]:
        return None
    return apply_mutations(seq, muts)


def _canon_keys(canon, pid: str, mutstr: str):
    keys = set()
    for wt, pos, mt in parse_mut_str(mutstr) or []:
        c = canon(pid, wt, pos, mt)
        if c is None:
            return None
        keys.add(c)
    return frozenset(keys)


def _mmseqs_lib_vs_mgnify_train(mega_pids: dict[str, str], threads: int = 8) -> dict[str, str]:
    """Run MMseqs2 (-s 7.5 -e 10 --max-seqs 500) of mega_splits val+test lib:* proteins against mgnify_train.fa."""
    train_fa = data_file('raw', 'mgnify_train.fa')
    if not os.path.exists(train_fa):
        raise FileNotFoundError(f'Missing {train_fa}')
    train_hashes = set()
    with open(train_fa) as fh:
        for line in fh:
            if not line.startswith('>'):
                train_hashes.add(_sha1(line.strip()))

    cls = {}
    with tempfile.TemporaryDirectory(prefix='mega_vs_mgnify_') as td:
        q_fa = os.path.join(td, 'mega_queries.fa')
        out_m8 = os.path.join(td, 'mega_vs_mgnify.m8')
        tmp_d = os.path.join(td, 'tmp')
        with open(q_fa, 'w') as fh:
            for pid, seq in sorted(mega_pids.items()):
                if seq:
                    fh.write(f'>{pid}\n{seq}\n')
        subprocess.run(
            [
                MMSEQS_BIN, 'easy-search', q_fa, train_fa, out_m8, tmp_d,
                '-s', '7.5', '-e', '10', '--max-seqs', '500', '--threads', str(threads),
                '--format-output', 'query,target,fident,alnlen,qlen,tlen,evalue,bits',
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        m8 = pd.read_csv(out_m8, sep='\t', names=['q', 't', 'fident', 'alnlen', 'qlen', 'tlen', 'evalue', 'bits'])
        m8['cov'] = m8['alnlen'] / m8['qlen'].replace(0, np.nan)
        hits_by_q = collections.defaultdict(list)
        for q, f, c, e in zip(m8['q'], m8['fident'], m8['cov'], m8['evalue']):
            hits_by_q[str(q)].append((float(f), float(c), float(e)))
        for pid, seq in mega_pids.items():
            if _sha1(seq) in train_hashes:
                cls[pid] = 'sameprot'
            else:
                cls[pid] = classify_hits(hits_by_q.get(pid, []))
    return cls


def _build_literature_exact_matchers(prots: pd.DataFrame, mm: pd.DataFrame):
    """Build exact (wt_seq, mut_seq) and aligned inv_to_test_pos matchers including lib:* proteins."""
    pid_to_seq = dict(zip(prots['pid'], prots['seq']))
    resmaps = pd.read_pickle(os.path.join(WORK_DATA_DIR, 'inventory_proteins', 'pdb_resmaps.pkl'))

    cand = mm[(mm['fident'] >= 0.90) & (mm['cov_min'] >= 0.80)]
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.end_open_gap_score = 0
    aligner.end_extend_gap_score = 0
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -1
    aligner.substitution_matrix = Align.substitution_matrices.load('BLOSUM62')

    inv_to_test_pos = collections.defaultdict(dict)

    def register_pair(inv_pid: str, test_pid: str):
        iseq = pid_to_seq.get(inv_pid, '')
        tseq = pid_to_seq.get(test_pid, '')
        if not iseq or not tseq:
            return
        if iseq == tseq:
            inv_to_test_pos[inv_pid][test_pid] = {i: i for i in range(1, len(iseq) + 1)}
            return
        a = next(iter(aligner.align(iseq, tseq)))
        A, B = str(a[0]), str(a[1])
        cols = [(x, y) for x, y in zip(A, B) if x != '-' and y != '-']
        if not cols:
            return
        fid = sum(1 for x, y in cols if x == y) / len(cols)
        cov = len(cols) / min(len(iseq), len(tseq))
        if fid < 0.90 or cov < 0.80:
            return
        ii = ti = 0
        mp = {}
        for x, y in zip(A, B):
            if x != '-':
                ii += 1
            if y != '-':
                ti += 1
            if x != '-' and y != '-':
                mp[ii] = ti
        inv_to_test_pos[inv_pid][test_pid] = mp

    seq_to_inv = collections.defaultdict(list)
    for pid, s in pid_to_seq.items():
        if str(pid).startswith('inv:'):
            seq_to_inv[s].append(pid)
    for pid, s in pid_to_seq.items():
        if str(pid).startswith('lib:'):
            for ipid in seq_to_inv.get(s, ()):
                inv_to_test_pos[ipid][pid] = {i: i for i in range(1, len(s) + 1)}

    for p_id, q_id in zip(cand['p'], cand['q']):
        ps, qs = str(p_id), str(q_id)
        if ps.startswith('inv:') and qs.startswith('lib:'):
            register_pair(ps, qs)
        elif qs.startswith('inv:') and ps.startswith('lib:'):
            register_pair(qs, ps)

    def project_inv(by_pid):
        t_vars = collections.defaultdict(set)
        t_sgls = collections.defaultdict(set)
        for ipid, mut_lists in by_pid.items():
            for tpid, pos_map in inv_to_test_pos.get(ipid, {}).items():
                tseq = pid_to_seq[tpid]
                for mlist in mut_lists:
                    proj = []
                    ok = True
                    for wt, ipos, mt in mlist:
                        tpos = pos_map.get(ipos)
                        if tpos is None or tpos < 1 or tpos > len(tseq) or tseq[tpos - 1] != wt:
                            ok = False
                            break
                        proj.append((wt, tpos, mt))
                    if ok and proj:
                        fs = frozenset(proj)
                        t_vars[tpid].add(fs)
                        t_sgls[tpid].update(fs)
        return t_vars, t_sgls

    # 1. DDMut: S9028 + SM1662
    S9 = pd.read_csv(data_file('S9028.csv'))
    s9_pairs, s9_by = set(), collections.defaultdict(list)
    for x, rtype in zip(S9['pdb_mut_chain'].astype(str), S9['type'].astype(str)):
        m = re.match(r'^([0-9A-Za-z]{4})_([A-Z])(-?\d+[A-Za-z]?)([A-Z])_([A-Za-z0-9]+)$', x)
        if not m:
            continue
        code, wt_m, resi_s, mt_m, ch = m.group(1).upper(), m.group(2), m.group(3), m.group(4), m.group(5)
        rl = resmaps.get(f'{code}_{ch}')
        if not rl:
            continue
        idx_map = {r_str: idx for idx, (r_str, _) in enumerate(rl)}
        if resi_s not in idx_map:
            continue
        idx = idx_map[resi_s]
        pdb_seq = ''.join(aa for _, aa in rl)
        ipid = f'inv:ddmut9028:{code}_{ch}'
        if rtype.lower().startswith('f') and pdb_seq[idx] == wt_m:
            s9_pairs.add((pdb_seq, pdb_seq[:idx] + mt_m + pdb_seq[idx + 1:]))
            s9_by[ipid].append([(wt_m, idx + 1, mt_m)])
        elif rtype.lower().startswith('r') and pdb_seq[idx] == mt_m:
            s9_pairs.add((pdb_seq[:idx] + wt_m + pdb_seq[idx + 1:], pdb_seq))
            s9_by[ipid].append([(wt_m, idx + 1, mt_m)])

    SM = pd.concat([pd.read_csv(data_file('DD_SM1218.csv')), pd.read_csv(data_file('DD_SM444.csv'))], ignore_index=True)
    sm_pairs, sm_by = set(), collections.defaultdict(list)
    for struc, mmlab, rtype in zip(SM['struc'].astype(str), SM['mm_label'].astype(str), SM['type'].astype(str)):
        m_st = re.match(r'^([0-9A-Za-z]{4})_([A-Za-z0-9]+)$', struc.strip())
        if not m_st:
            continue
        code, ch = m_st.group(1).upper(), m_st.group(2)
        parts = [p for p in re.split(r'[_:;]', mmlab.strip()) if p]
        ptoks = [re.match(r'^([A-Z])(-?\d+[A-Za-z]?)([A-Z])$', p) for p in parts]
        if not ptoks or any(t is None for t in ptoks):
            continue
        rl = resmaps.get(f'{code}_{ch}')
        if not rl:
            continue
        idx_map = {r_str: idx for idx, (r_str, _) in enumerate(rl)}
        if any(t.group(2) not in idx_map for t in ptoks):
            continue
        pdb_seq = ''.join(aa for _, aa in rl)
        ipid = f'inv:ddmutsm1662:{code}_{ch}'
        if rtype.strip() == 'F' and all(pdb_seq[idx_map[t.group(2)]] == t.group(1) for t in ptoks):
            arr = list(pdb_seq)
            ml = []
            for t in ptoks:
                ix = idx_map[t.group(2)]
                arr[ix] = t.group(3)
                ml.append((t.group(1), ix + 1, t.group(3)))
            sm_pairs.add((pdb_seq, ''.join(arr)))
            sm_by[ipid].append(ml)
        elif rtype.strip() == 'R' and all(pdb_seq[idx_map[t.group(2)]] == t.group(3) for t in ptoks):
            arr = list(pdb_seq)
            ml = []
            for t in ptoks:
                ix = idx_map[t.group(2)]
                arr[ix] = t.group(1)
                ml.append((t.group(1), ix + 1, t.group(3)))
            sm_pairs.add((''.join(arr), pdb_seq))
            sm_by[ipid].append(ml)

    s9_tv, s9_ts = project_inv(s9_by)
    sm_tv, sm_ts = project_inv(sm_by)

    # 2. GeoDDG-3D (S8754 + GeoFitness DMS WT FASTA)
    gs_pairs, gs_by = set(), collections.defaultdict(list)
    gs_raw = data_file('raw', 'GS_S8754.csv')
    if os.path.exists(gs_raw):
        GS = pd.read_csv(gs_raw)
        s8_df = pd.read_csv(os.path.join(PREP_DIR, 's8754_mapped.csv'), low_memory=False)
        for ws, ms in zip(GS['wt_seq'].astype(str), GS['mut_seq'].astype(str)):
            gs_pairs.add((ws, ms))
        for r in s8_df.itertuples(index=False):
            muts = parse_mut_str(getattr(r, 'mut_type', ''))
            if muts:
                gs_by_pid_key = f'inv:geoddg8754:{r.code}_{r.chain}'
                gs_by[gs_by_pid_key].append(muts)
    else:
        s8_df = pd.read_csv(os.path.join(PREP_DIR, 's8754_mapped.csv'), low_memory=False)
        for r in s8_df.itertuples(index=False):
            gs_pairs.add((str(r.wt_seq), str(r.mut_seq)))
            muts = parse_mut_str(getattr(r, 'mut_type', ''))
            if muts:
                gs_by[f'inv:geoddg8754:{r.code}_{r.chain}'].append(muts)
    gs_tv, gs_ts = project_inv(gs_by)

    gf, nm = {}, ''
    with open(data_file('raw', 'geofitness_dms_wt.fasta')) as fh:
        for line in fh:
            if line.startswith('>'):
                nm = line[1:].strip()
            elif line.strip():
                gf[nm] = gf.get(nm, '') + line.strip()

    # 3. DDGemb (S2450)
    s24_fa, cur_h = {}, ''
    with open(data_file('S2450.fasta')) as fh:
        for line in fh:
            if line.startswith('>'):
                cur_h = line[1:].strip()
            elif line.strip():
                s24_fa[cur_h] = line.strip()
    s24_tsv = pd.read_csv(data_file('S2450.tsv'), sep='\t')
    s24_pairs, s24_by = set(), collections.defaultdict(list)
    for r in s24_tsv.itertuples(index=False):
        hid = str(r.PDB)
        wt_c, pos_i, mt_c = str(r.WT), int(r.POS), str(r.MT)
        sq = s24_fa.get(hid, '')
        if sq and 1 <= pos_i <= len(sq) and sq[pos_i - 1] == wt_c:
            msq = sq[:pos_i - 1] + mt_c + sq[pos_i:]
            s24_pairs.add((sq, msq))
            s24_pairs.add((msq, sq))
            s24_by[f'inv:ddgemb2450:{hid}'].append([(wt_c, pos_i, mt_c)])
            s24_by[f'inv:ddgemb2450:{hid}'].append([(mt_c, pos_i, wt_c)])
    s24_tv, s24_ts = project_inv(s24_by)

    def count_lit_exact(d: pd.DataFrame, iid: str):
        ex = co = 0
        for pid, seq, mut in zip(d['pid'], d['seq'], d['mutation']):
            muts = parse_mut_str(mut)
            if not muts:
                continue
            fs = frozenset(muts)
            msq = _mutant_seq(seq, mut)
            if iid == 'ddgemb_s2450':
                hit_ex = (msq is not None and (seq, msq) in s24_pairs) or (fs in s24_tv.get(pid, ()))
                hit_co = (not hit_ex) and (len(fs) > 1) and (fs <= s24_ts.get(pid, set()))
            elif iid == 'geoddg_s8754':
                hit_ex = (msq is not None and (seq, msq) in gs_pairs) or (fs in gs_tv.get(pid, ()))
                hit_co = (not hit_ex) and (len(fs) > 1) and (fs <= gs_ts.get(pid, set()))
            elif iid == 'ddmut':
                hit_ex = (
                    (msq is not None and ((seq, msq) in s9_pairs or (seq, msq) in sm_pairs))
                    or (fs in s9_tv.get(pid, ())) or (fs in sm_tv.get(pid, ()))
                )
                sgls = s9_ts.get(pid, set()) | sm_ts.get(pid, set())
                hit_co = (not hit_ex) and (len(fs) > 1) and (fs <= sgls)
            else:
                hit_ex = hit_co = False
            ex += int(hit_ex)
            co += int(hit_co)
        return ex, co

    geofit_seqs = list(gf.values())
    return count_lit_exact, geofit_seqs


def _mmseqs_esm_msr_mega_vs_mgnify_rocklin(mega_train_codes: set[str], lib: pd.DataFrame, threads: int = 8):
    """Run MMseqs2 of MGnify scaffolds (all + HR-heldout) and Rocklin designs (all + HR-heldout)
    against Canonical MegaScale train library sequences (239 scaffolds -> distinct WT seqs)."""
    tr = lib[lib['code_wt'].isin(mega_train_codes)].drop_duplicates('wt_seq')
    hr_flags = pd.read_csv(os.path.join(_REPO_ROOT, 'analysis', 'reference', 'tsuboyama_rule_flags.csv'), dtype={'item_id': str})
    mg_path = repo_data('mgnify', 'mgnify_mapped.csv')
    mg_df = pd.read_csv(mg_path, usecols=['code_wt', 'wt_seq', 'wt_split'], low_memory=False)
    mg_df['is_rocklin'] = mg_df['wt_split'].isna()
    sc_df = mg_df.drop_duplicates('code_wt')
    row_counts = mg_df['code_wt'].value_counts().to_dict()

    results = {}
    with tempfile.TemporaryDirectory(prefix='mega_vs_mgrk_') as td:
        tr_fa = os.path.join(td, 'mega_train.fa')
        q_fa = os.path.join(td, 'mg_queries.fa')
        out_m8 = os.path.join(td, 'mg_vs_mega.m8')
        tmp_d = os.path.join(td, 'tmp')
        with open(tr_fa, 'w') as fh:
            for r in tr.itertuples():
                fh.write(f'>{r.Index}\n{r.wt_seq}\n')
        with open(q_fa, 'w') as fh:
            for r in sc_df.itertuples():
                fh.write(f'>{r.code_wt}\n{r.wt_seq}\n')
        subprocess.run(
            [
                MMSEQS_BIN, 'easy-search', q_fa, tr_fa, out_m8, tmp_d,
                '-s', '7.5', '-e', '10', '--max-seqs', '500', '--threads', str(threads),
                '--format-output', 'query,target,fident,alnlen,qlen,tlen,evalue,bits,qcov',
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        m8 = pd.read_csv(out_m8, sep='\t', names=['q', 't', 'fident', 'alnlen', 'qlen', 'tlen', 'evalue', 'bits', 'qcov'])
        hits = {q: list(zip(g['fident'].astype(float), g['qcov'].astype(float), g['evalue'].astype(float)))
                for q, g in m8.groupby('q')}
        trseqs = set(tr['wt_seq'])

        rows = []
        for r in sc_df.itertuples():
            wt = r.code_wt
            cls = 'sameprot' if r.wt_seq in trseqs else classify_hits(hits.get(wt, []))
            rows.append((wt, bool(r.is_rocklin), cls, int(row_counts.get(wt, 0))))
        cdf = pd.DataFrame(rows, columns=['code_wt', 'is_rocklin', 'cls', 'n_rows'])

        hr_mg_clean = set(hr_flags.loc[(hr_flags['dataset'] == 'mgnify') & (~hr_flags['homologous'].astype(bool)), 'item_id'])
        hr_rk_clean = set(hr_flags.loc[(hr_flags['dataset'] == 'rocklin_denovo') & (~hr_flags['homologous'].astype(bool)), 'item_id'])

        for ds_tag, is_rk_val, clean_set in [
            ('mgnify_all', False, None),
            ('mgnify_hr_heldout', False, hr_mg_clean),
            ('rocklin_all', True, None),
            ('rocklin_hr_heldout', True, hr_rk_clean),
        ]:
            sub = cdf[cdf['is_rocklin'] == is_rk_val]
            if clean_set is not None:
                sub = sub[sub['code_wt'].isin(clean_set)]
            n_tot = int(sub['n_rows'].sum())
            p_n = int(sub.loc[sub['cls'] == 'sameprot', 'n_rows'].sum())
            H_n = int(sub.loc[sub['cls'] == 'H', 'n_rows'].sum())
            h_n = int(sub.loc[sub['cls'] == 'h', 'n_rows'].sum())
            results[ds_tag] = (n_tot, p_n, H_n, h_n)
    return results


def main():
    print('[audit] Loading core leak_audit structures...')
    prots = pd.read_pickle(os.path.join(WORK_DATA_DIR, 'proteins.pkl'))
    seq_lens = {pid: len(s) for pid, s in zip(prots['pid'], prots['seq'])}
    fam = dict(zip(prots['pid'], prots['family']))
    fm = pickle.load(open(os.path.join(WORK_DATA_DIR, 'family_maps.pkl'), 'rb'))
    maps = fm['maps']
    pid_fam = {pid: v[0] for pid, v in maps.items()}
    canon = make_canon(maps)

    mm = pd.read_csv(os.path.join(WORK_DATA_DIR, 'mmseqs_pairs.csv'))
    mm_adj = collections.defaultdict(list)
    for a, b, f, e, al in zip(mm['p'], mm['q'], mm['fident'], mm['evalue'], mm['alnlen']):
        mm_adj[a].append((b, float(f), float(e), int(al)))
        mm_adj[b].append((a, float(f), float(e), int(al)))

    fs_adj = collections.defaultdict(list)
    fs_pkl = os.path.join(WORK_DATA_DIR, 'foldseek_hits_dom_pg.pkl')
    if os.path.exists(fs_pkl):
        fs_df = pd.read_pickle(fs_pkl)
        for r in fs_df.itertuples(index=False):
            fs_adj[r.q_pid].append((r.t_pid, float(r.struct_evalue), float(r.qcov), float(r.qtmscore)))

    lib = pd.read_pickle(os.path.join(WORK_DATA_DIR, 'megascale_libraries.pkl'))
    msv = pd.read_pickle(os.path.join(WORK_DATA_DIR, 'megascale_variants.pkl'))
    msv = msv[msv['mutation'].notna()]
    capped_sp = pickle.load(open(os.path.join(WORK_DATA_DIR, 'capped_split_sets.pkl'), 'rb'))
    mega_sp_raw = pickle.load(open(repo_data('mega_splits.pkl'), 'rb'))
    mega_sp = {k: {norm_wt_name(x)[1] for x in mega_sp_raw[k]} for k in ('train', 'val', 'test')}

    # Load mega_splits-val and mega_splits-test task tables
    mega_tests = _load_mega_testsets(lib)
    all_tests = load_testsets()

    # ------------------------------------------------------------------
    # Build Megascale-trained inventory variant sets (`esm_msr_capped`, `esm_msr_mega`)
    # ------------------------------------------------------------------
    class MSInventory:
        def __init__(self, iid: str, scaffolds: set[str]):
            self.iid = iid
            self.scaffolds = set(scaffolds)
            self.pids = expand_lib_pids(lib, self.scaffolds)
            self.variants = collections.defaultdict(set)
            self.singles = collections.defaultdict(set)
            self.families = {pid_fam[p] for p in self.pids if p in pid_fam}
            sub = msv[msv['code_wt'].isin(self.scaffolds) | msv['code'].isin(self.scaffolds)]
            for code, mutstr in zip(sub['code'], sub['mutation']):
                pid = 'lib:' + str(code)
                if pid not in maps:
                    continue
                keys = _canon_keys(canon, pid, mutstr)
                if not keys:
                    continue
                f = pid_fam[pid]
                self.variants[f].add(keys)
                self.singles[f].update(keys)
                self.families.add(f)

    ms_invs = {
        'esm_msr_capped': MSInventory('esm_msr_capped', set(capped_sp['train'])),
        'esm_msr_mega': MSInventory('esm_msr_mega', mega_sp['train']),
    }

    # Precompute EsmTherm & IFUM sequence sets
    print('[audit] Loading EsmTherm S2 & IFUM Dataset2 sequence pools...')
    et = pd.read_csv(data_file('raw', 'esmtherm_pcbi.1012248.s006.csv'), usecols=['split', 'sequence'])
    et_train_seqs, et_val_seqs = set(et.loc[et['split'] == 'train', 'sequence']), set(et.loc[et['split'] == 'val', 'sequence'])

    ifum_df = pd.read_csv(data_file('ifum_train_proteins.csv'))
    d2 = msv[pd.to_numeric(msv['dG_ML'], errors='coerce').notna()]
    d2_seq = [_mutant_seq(lib.at[c, 'wt_seq'], m) if c in lib.index else None for c, m in zip(d2['code'], d2['mutation'])]
    d2 = d2.assign(mseq=d2_seq)
    if_train_seqs = set(d2.loc[d2['code_wt'].isin(set(ifum_df.loc[ifum_df['split'] == 'train', 'code'])), 'mseq'].dropna())
    if_vt_seqs = set(d2.loc[d2['code_wt'].isin(set(ifum_df.loc[ifum_df['split'] != 'train', 'code'])), 'mseq'].dropna())

    def split_scaffolds(csv_name, splits=('train', 'val')):
        d = pd.read_csv(data_file(csv_name))
        return {norm_wt_name(x)[1] for x in d.loc[d['split'].isin(splits), 'code'].astype(str)}

    INV_PIDS = {
        'esm_msr_capped': ms_invs['esm_msr_capped'].pids,
        'esm_msr_mega': ms_invs['esm_msr_mega'].pids,
        'esmtherm': expand_lib_pids(lib, split_scaffolds('esmtherm_train_proteins.csv')),
        'ifum': expand_lib_pids(lib, split_scaffolds('ifum_train_proteins.csv')),
        'ddgemb_s2450': {x for x in prots['pid'] if str(x).startswith('inv:ddgemb2450:')},
        'geoddg_s8754': {x for x in prots['pid'] if str(x).startswith('inv:geoddg8754:')},
        'ddmut': {x for x in prots['pid'] if str(x).startswith(('inv:ddmut9028:', 'inv:ddmutsm1662:'))},
    }

    def classify_pid(pid: str, inv_set: set[str], inv_fams: set, use_struct: bool, extra_same=frozenset()):
        if fam.get(pid) in inv_fams or pid in extra_same:
            return 'sameprot'
        L = seq_lens.get(pid, 0)
        if L <= 0:
            return 'none'
        seq_hits = [(f, al / L, e) for q, f, e, al in mm_adj.get(pid, ()) if q in inv_set]
        struct_hits = [(e, cov, qtm) for t, e, cov, qtm in fs_adj.get(pid, ()) if t in inv_set] if use_struct else []
        return classify_hits(seq_hits, struct_hits)

    # ESM3dG on mega_splits-val and mega_splits-test
    print('[audit] Running ESM3dG exact + MMseqs2 homology against MGnify training index...')
    mg_idx = pd.read_csv(data_file('raw', 'mgnify_index.csv'), usecols=['split', 'seq'])
    esm3dg_train_hashes = set(mg_idx.loc[mg_idx['split'] == 'train', 'seq'].astype(str).map(_sha1))
    mega_pids = {}
    for d in mega_tests.values():
        for pid, sq in zip(d['pid'], d['seq']):
            if sq:
                mega_pids[pid] = sq
    esm3dg_cls = _mmseqs_lib_vs_mgnify_train(mega_pids, threads=8)

    # Literature exact matchers on mega_splits-val and mega_splits-test
    print('[audit] Building literature exact matchers for DDGemb/DDMut/GeoDDG-3D on lib:* proteins...')
    count_lit_exact, geofit_seqs = _build_literature_exact_matchers(prots, mm)

    audit_rows: list[dict] = []

    def record(inv_id: str, ds_key: str, n: int, exact: int = 0, constituent: int = 0,
               P: int = 0, H: int = 0, h: int = 0, V: int = 0, D: int = 0, bad: int = 0,
               unverified_m: bool = False, note: str = ''):
        code = _code_for(n, exact, constituent, P, H, h, V=V, D=D, bad=bad, unverified_m=unverified_m)
        # On canonical MegaScale (mega_splits-val/test), canonical-split models share mega_splits internal homology P/H/h
        # without having trained on the test set; record both raw overlap flag and canonical-comparability metadata.
        has_ov = _has_overlap_for_bold(n, exact, constituent, P, H, D=D, bad=bad)
        audit_rows.append({
            'inventory': inv_id,
            'dataset': ds_key,
            'n': int(n),
            'exact': int(exact),
            'constituent': int(constituent),
            'P': int(P),
            'H': int(H),
            'h': int(h),
            'V': int(V),
            'D': int(D),
            'bad': int(bad),
            'code': code,
            'has_overlap_std': bool(has_ov),
            'note': note,
        })

    # ------------------------------------------------------------------
    # PART A: All inventories on `tsuboyama_mega_val` and `tsuboyama_mega_test`
    # ------------------------------------------------------------------
    print('[audit] Evaluating all inventories on tsuboyama_mega_val and tsuboyama_mega_test...')
    for ds_key, d in mega_tests.items():
        n = len(d)
        # 1. MegaScale retrains (`esm_msr_capped`, `esm_msr_mega`)
        fams_row = [pid_fam.get(pid) for pid in d['pid']]
        keys_row = [_canon_keys(canon, pid, mut) for pid, mut in zip(d['pid'], d['mutation'])]
        for iid, inv in ms_invs.items():
            ex = co = sp_cnt = 0
            for f_r, k_r in zip(fams_row, keys_row):
                if f_r is None or f_r not in inv.families:
                    continue
                if k_r and k_r in inv.variants.get(f_r, ()):
                    ex += 1
                elif k_r and k_r <= inv.singles.get(f_r, set()):
                    co += 1
                else:
                    sp_cnt += 1
            rel = {pid: classify_pid(pid, inv.pids, inv.families, False) for pid in d['pid'].unique()}
            rc = d['pid'].map(rel).value_counts().to_dict()
            P_cnt = max(sp_cnt, int(rc.get('sameprot', 0)) - ex - co)
            V_cnt = n if (iid == 'esm_msr_mega' and ds_key == 'tsuboyama_mega_val') else 0
            record(iid, ds_key, n, exact=ex, constituent=co, P=P_cnt, H=rc.get('H', 0), h=rc.get('h', 0), V=V_cnt)

        # 2. EsmTherm & IFUM
        mseqs = [_mutant_seq(s, m) for s, m in zip(d['seq'], d['mutation'])]
        for iid, tr_s, va_s, unv in (
            ('esmtherm', et_train_seqs, et_val_seqs, False),
            ('ifum', if_train_seqs, if_vt_seqs, True),
        ):
            inv_set = INV_PIDS[iid]
            inv_fams = {fam[x] for x in inv_set if x in fam}
            rel = {pid: classify_pid(pid, inv_set, inv_fams, False) for pid in d['pid'].unique()}
            rc = d['pid'].map(rel).value_counts().to_dict()
            ex = sum(1 for x in mseqs if x and x in tr_s)
            vo = sum(1 for x in mseqs if x and x in va_s and x not in tr_s)
            P_cnt = max(0, int(rc.get('sameprot', 0)) - ex)
            record(iid, ds_key, n, exact=ex, P=P_cnt, H=rc.get('H', 0), h=rc.get('h', 0), V=vo, unverified_m=unv)

        # 3. ESM3dG (MGnify)
        ex_e3 = sum(1 for x in mseqs if x and _sha1(x) in esm3dg_train_hashes)
        rc_e3 = d['pid'].map(lambda pid: esm3dg_cls.get(pid, 'none')).value_counts().to_dict()
        P_e3 = max(0, int(rc_e3.get('sameprot', 0)) - ex_e3)
        record('esm3dg_mgnify', ds_key, n, exact=ex_e3, P=P_e3, H=rc_e3.get('H', 0), h=rc_e3.get('h', 0))

        # 4. GeoDDG-3D, DDGemb, DDMut
        geofit_pids = {
            pid for pid, s in d[['pid', 'seq']].drop_duplicates('pid').itertuples(index=False)
            if len(s) >= 30 and any(s in g or g in s for g in geofit_seqs)
        }
        for iid in ('geoddg_s8754', 'ddgemb_s2450', 'ddmut'):
            inv_set = INV_PIDS[iid]
            inv_fams = {fam[x] for x in inv_set if x in fam}
            extra = geofit_pids if iid == 'geoddg_s8754' else frozenset()
            rel = {pid: classify_pid(pid, inv_set, inv_fams, False, extra) for pid in d['pid'].unique()}
            rc = d['pid'].map(rel).value_counts().to_dict()
            ex, co = count_lit_exact(d, iid)
            P_cnt = max(0, int(rc.get('sameprot', 0)) - ex - co)
            record(iid, ds_key, n, exact=ex, constituent=co, P=P_cnt, H=rc.get('H', 0), h=rc.get('h', 0))

        # 5. Rosetta (Rocklin 2017 design calibration)
        n_ros = int(d['pid'].str[4:].str.match(ROCKLIN2017).sum())
        record('rosetta_beta_nov16', ds_key, n, V=n_ros)

        # 6. Corpus zero-shot
        record('corpus', ds_key, n)

    # ------------------------------------------------------------------
    # PART B: Audit `esm_msr_mega` against ALL remaining Table S7 benchmarks
    # ------------------------------------------------------------------
    print('[audit] Auditing esm_msr_mega across all remaining benchmarks (Capped, EXT13, Domainome, PGym, MGnify, Rocklin)...')
    inv_mega = ms_invs['esm_msr_mega']
    STRUCT_DS = {'domainome', 'domainome_low_id', 'proteingym'}
    hr_flags = pd.read_csv(os.path.join(_REPO_ROOT, 'analysis', 'reference', 'tsuboyama_rule_flags.csv'))
    hr_dom_clean = {'dom:' + x for x in hr_flags.loc[(hr_flags['dataset'] == 'domainome') & (~hr_flags['homologous']), 'item_id']}
    hr_pg_clean = {'pg:' + x for x in hr_flags.loc[(hr_flags['dataset'] == 'proteingym') & (~hr_flags['homologous']), 'item_id']}

    def eval_mega_on_df(ds_name: str, d: pd.DataFrame, use_struct: bool):
        n = len(d)
        fams_row = [pid_fam.get(pid) for pid in d['pid']]
        keys_row = [_canon_keys(canon, pid, mut) if f_r in inv_mega.families else None
                    for pid, mut, f_r in zip(d['pid'], d['mutation'], fams_row)]
        ex = co = sp_cnt = 0
        for f_r, k_r in zip(fams_row, keys_row):
            if f_r is None or f_r not in inv_mega.families:
                continue
            if k_r and k_r in inv_mega.variants.get(f_r, ()):
                ex += 1
            elif k_r and k_r <= inv_mega.singles.get(f_r, set()):
                co += 1
            else:
                sp_cnt += 1
        rel = {pid: classify_pid(pid, inv_mega.pids, inv_mega.families, use_struct) for pid in d['pid'].unique()}
        rc = d['pid'].map(rel).value_counts().to_dict()
        P_cnt = max(sp_cnt, int(rc.get('sameprot', 0)) - ex - co)
        record('esm_msr_mega', ds_name, n, exact=ex, constituent=co, P=P_cnt, H=rc.get('H', 0), h=rc.get('h', 0))

    target_ds_list = [
        'tsu_capped_val', 'tsu_capped_test',
        's571', 's783', 's2648', 's8754', 's669', 's461', 'ssym', 'q3421', 'k3822', 'k2369', 'ptmul', 'ptmuld',
        'domainome', 'proteingym',
    ]
    for ds_name in target_ds_list:
        d = all_tests[ds_name]
        out_name = 'PG avg' if ds_name == 'proteingym' else ds_name
        eval_mega_on_df(out_name, d, use_struct=(ds_name in STRUCT_DS))

    # M1261 (1,261 rows from data/preprocessed/m1261_mapped.csv): MMseqs2 vs mega_splits train (239 domains)
    m12_df = pd.read_csv(os.path.join(REPO_ROOT, 'data', 'preprocessed', 'm1261_mapped.csv'))
    m12_df['cc'] = m12_df['code'].astype(str) + '_' + m12_df['chain'].astype(str)
    m12_wt = m12_df[['cc', 'wt_seq']].drop_duplicates('cc')
    tr_mega = lib[lib['code_wt'].isin(mega_sp['train'])].drop_duplicates('wt_seq')
    with tempfile.TemporaryDirectory(prefix='m1261_vs_mega_') as td:
        q_fa = os.path.join(td, 'm1261.fa')
        t_fa = os.path.join(td, 'mega_tr.fa')
        m8_p = os.path.join(td, 'out.m8')
        with open(q_fa, 'w') as fh:
            for r in m12_wt.itertuples():
                fh.write(f'>{r.cc}\n{r.wt_seq}\n')
        with open(t_fa, 'w') as fh:
            for r in tr_mega.itertuples():
                fh.write(f'>{r.Index}\n{r.wt_seq}\n')
        subprocess.run(
            [
                MMSEQS_BIN, 'easy-search', q_fa, t_fa, m8_p, os.path.join(td, 'tmp'),
                '-s', '7.5', '-e', '10', '--max-seqs', '500', '--threads', '8',
                '--format-output', 'query,target,fident,alnlen,qlen,tlen,evalue,bits,qcov',
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        m8_12 = pd.read_csv(m8_p, sep='\t', names=['q', 't', 'fident', 'alnlen', 'qlen', 'tlen', 'evalue', 'bits', 'qcov'])
        h12 = {q: list(zip(g['fident'].astype(float), g['qcov'].astype(float), g['evalue'].astype(float))) for q, g in m8_12.groupby('q')}
        tr_seqs_mega = set(tr_mega['wt_seq'])
        cls_12 = {r.cc: ('sameprot' if r.wt_seq in tr_seqs_mega else classify_hits(h12.get(r.cc, []))) for r in m12_wt.itertuples()}
    rc12 = m12_df['cc'].map(cls_12).value_counts().to_dict()
    record('esm_msr_mega', 'm1261', len(m12_df), P=rc12.get('sameprot', 0), H=rc12.get('H', 0), h=rc12.get('h', 0))

    # Also evaluate esm_msr_mega specifically on HR-heldout Domainome (436) and HR-heldout ProteinGym (176)
    dom_ho = all_tests['domainome'][all_tests['domainome']['pid'].isin(hr_dom_clean)]
    pg_ho = all_tests['proteingym'][all_tests['proteingym']['pid'].isin(hr_pg_clean)]
    eval_mega_on_df('domainome_hr_heldout', dom_ho, use_struct=True)
    eval_mega_on_df('proteingym_hr_heldout', pg_ho, use_struct=True)

    # Canonical MGnify & Rocklin MMseqs2 homology against mega_splits train (239)
    print('[audit] Running MMseqs2 of MGnify/Rocklin scaffolds against mega_splits train (239 domains)...')
    mgrk = _mmseqs_esm_msr_mega_vs_mgnify_rocklin(mega_sp['train'], lib, threads=8)
    for ds_tag, (n_tot, p_n, H_n, h_n) in mgrk.items():
        record('esm_msr_mega', ds_tag, n_tot, P=p_n, H=H_n, h=h_n)

    out_df = pd.DataFrame(audit_rows)
    out_path = results_dir('supplementary_figs', create=True) / 'source_data' / '_canonical_megascale_leak_audit.csv'
    atomic_to_csv(out_df, out_path, index=False)
    print(f'\n[audit] Saved {len(out_df)} audit rows to {out_path}')
    print('\n=== Summary on tsuboyama_mega_val & tsuboyama_mega_test ===')
    sub_m = out_df[out_df['dataset'].isin(['tsuboyama_mega_val', 'tsuboyama_mega_test'])]
    print(sub_m[['inventory', 'dataset', 'n', 'code', 'has_overlap_std']].to_string(index=False))
    print('\n=== Summary of esm_msr_mega across other datasets ===')
    sub_e = out_df[(out_df['inventory'] == 'esm_msr_mega') & (~out_df['dataset'].isin(['tsuboyama_mega_val', 'tsuboyama_mega_test']))]
    print(sub_e[['dataset', 'n', 'code', 'has_overlap_std']].to_string(index=False))


if __name__ == '__main__':
    main()
