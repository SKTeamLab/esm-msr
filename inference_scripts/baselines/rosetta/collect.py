"""Step 4: parse the cartesian_ddg outputs into the harness prediction file (login node, light):
  python collect.py --out rosetta_predictions_rocklin --dest results/rosetta_rocklin.csv
ddg_rosetta = mean over rounds of MUT total - mean over rounds of WT total (positive = destabilising); pred = -ddg_rosetta (higher = more
stable, like ddG_ML); pred_additive = -(sum of the component singles' ddg_rosetta) where every component single of the same scaffold was
computed (NaN otherwise).  Lists unfinished chunks in tasks/missing_chunks.txt (array indices to resubmit).
--singles DIR (repeatable) adds the singles of prepare_single_tasks.py's runs to the lookup behind pred_additive; their rows are not written to --dest."""
import argparse
import os
import re

import numpy as np
import pandas as pd

LINE = re.compile(r'^COMPLEX:\s+Round(\d+):\s+(\S+):\s+(-?[\d.]+)')


def parse_ddg_rounds(path):
    scores = {}
    for line in open(path):
        m = LINE.match(line)
        if m:
            scores.setdefault(m.group(2), {})[int(m.group(1))] = float(m.group(3))
    wt = scores.pop('WT', None)
    if not wt:
        return {}
    out = {}
    for lab, rmap in scores.items():
        mean_v = float(np.mean(list(rmap.values())) - np.mean(list(wt.values())))
        r3 = [rmap[r] - wt[r] if (r in rmap and r in wt) else np.nan for r in (1, 2, 3)]
        out[lab] = (mean_v, r3[0], r3[1], r3[2])
    return out


def parse_ddg(path):
    return {lab: vals[0] for lab, vals in parse_ddg_rounds(path).items()}


def load(out):
    """(tasks/mutations.csv of a run with its ddg_rosetta and per-round columns, NaN where not computed); writes tasks/missing_chunks.txt."""
    muts = pd.read_csv(f'{out}/tasks/mutations.csv', keep_default_na=False)
    n_chunks = len(pd.read_csv(f'{out}/tasks/chunks.csv'))
    ddg, missing = {}, []
    for k in range(n_chunks):
        f = f'{out}/ddg/chunk_{k:05d}/chunk_{k:05d}.ddg'
        res = parse_ddg_rounds(f) if os.path.exists(f) and os.path.exists(os.path.dirname(f) + '/DONE') else {}
        if not res:
            missing.append(k)
        ddg[k] = res
    vals = [ddg[c].get(lab, (np.nan, np.nan, np.nan, np.nan)) for c, lab in zip(muts.chunk, muts.label)]
    muts['ddg_rosetta'] = [v[0] for v in vals]
    for i in (1, 2, 3):
        muts[f'ddg_rosetta_{i}'] = [v[i] for v in vals]
    partial = sorted(set(muts.loc[muts.ddg_rosetta.isna(), 'chunk']) - set(missing))
    print(f'{out}: {muts.ddg_rosetta.notna().sum()}/{len(muts)} mutations computed; {len(missing)} chunks missing, {len(partial)} done but incomplete')
    if missing or partial:
        open(f'{out}/tasks/missing_chunks.txt', 'w').write(','.join(map(str, sorted(set(missing) | set(partial)))) + '\n')
    return muts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='rosetta_predictions_rocklin')
    p.add_argument('--dest', default='rosetta_rocklin_predictions.csv')
    p.add_argument('--singles', action='append', default=[], help='extra run directory holding constituent singles (for pred_additive)')
    a = p.parse_args()
    muts = load(a.out)
    runs = [muts] + [load(d) for d in a.singles]
    sng_df = pd.concat([r[~r.mut_type.str.contains(':')] for r in runs]).set_index(['code', 'mut_type'])
    assert sng_df.index.is_unique, 'a single was computed in two run directories'
    single = sng_df['ddg_rosetta'].to_dict()
    single_r = {i: sng_df[f'ddg_rosetta_{i}'].to_dict() for i in (1, 2, 3)}
    add = [v if ':' not in mt else sum(single.get((c, m), np.nan) for m in mt.split(':')) for c, mt, v in zip(muts.code, muts.mut_type, muts.ddg_rosetta)]
    muts['pred'] = -muts.ddg_rosetta
    muts['pred_additive'] = -np.array(add, dtype=float)
    for i in (1, 2, 3):
        add_i = [v if ':' not in mt else sum(single_r[i].get((c, m), np.nan) for m in mt.split(':')) for c, mt, v in zip(muts.code, muts.mut_type, muts[f'ddg_rosetta_{i}'])]
        muts[f'pred_{i}'] = -muts[f'ddg_rosetta_{i}']
        muts[f'pred_additive_{i}'] = -np.array(add_i, dtype=float)
    cols = ['uid', 'code', 'mut_type', 'ddg_rosetta', 'pred', 'pred_additive',
            'pred_1', 'pred_2', 'pred_3', 'pred_additive_1', 'pred_additive_2', 'pred_additive_3']
    muts[cols].to_csv(a.dest, index=False)
    print(f'wrote {a.dest} ({muts.pred_additive.notna().sum()}/{len(muts)} rows with pred_additive, 3 iterations retained)')


if __name__ == '__main__':
    main()
