"""MutateEverything (jozhang97/MutateEverything at the commit in third_party.lock, unmodified): inference on every
benchmark, with resource tracking. One process, one GPU.

Upstream's evaluation entry (main_train.py --eval) computes a detection metric that cannot run on the DMS assays (it
needs a protein with a strongly stabilizing mutation) and, with --dist_eval, shards the sets over several GPUs. This
script keeps upstream's model, dataset, collate function and prediction extraction (copied from engine_train.evaluate)
and drops the metric, so every set runs in one process in the same resources; scoring happens afterwards against
ESM-MSR's own rows. It writes results_<set>.csv (pdb_id, mut_info, scores, ddg_pred) like upstream.

Any MutateEverything checkpoint works: --resume stage1.pth (singles) or stage2.pth (singles + doubles). The model predicts
every single and double of a protein in one pass whatever subset is asked for; --mutants only chooses which rows are
requested. `single` requests no doubles, so the pair head is skipped (upstream's `only_eval_single`), which is the cheap
way to benchmark a singles model; `multi` requests only rows with two or more mutations; `both` is everything.

  everything: python mutate_everything_inference.py --resume CKPT --output_dir OUT --sets all
              (Tsuboyama val/test/testcomp, the 12 external sets, the 3 DMS, Domainome, ProteinGym)
  some:       --sets tsuboyama | external | dms | domainome | pgym | s669,ssym,val,test,DLG4_HUMAN_Faure_2021_binding_domain,...
  MGnify:     --sets rocklin (the 1,000 designs, single-sequence MSAs) | mgnify (the scaffolds with a ColabFold MSA), data/mgnify_me
              (prepare/build_mgnify_me_data.py); no --split_name needed

The prepared inputs live under $MUTATE_EVERYTHING_DIR/data/ (prepare/build_*_me_data.py write them; the MSAs are data).
Per-protein wall time, CPU, RAM, VRAM and I/O of the forward pass (and, separately, of the batch featurization, which
runs in this process) are recorded by default; --no_resource_tracking to skip.
"""
import os
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                 # paths
sys.path.insert(0, str(HERE.parent))          # resource_tracker
import paths  # noqa: E402
import resource_tracker  # noqa: E402

ME_DIR = str(paths.MUTATE_EVERYTHING_DIR)
if not os.path.isdir(ME_DIR):
    sys.exit(f'MutateEverything checkout not found at {ME_DIR} (inference_scripts/baselines/setup_third_party.sh, or MUTATE_EVERYTHING_DIR)')
os.chdir(ME_DIR)                              # upstream resolves models/, data/ and its own imports relative to its checkout
sys.path.insert(0, ME_DIR)
if os.path.isdir(os.path.join(ME_DIR, 'openfold', 'openfold')):
    sys.path.insert(0, os.path.join(ME_DIR, 'openfold'))

import numpy as np  # noqa: E402
for _alias, _builtin in (('object', object), ('int', int), ('float', float), ('bool', bool), ('str', str)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)
try:
    import types as _types
    import Bio.Data as _BioData
    if not hasattr(_BioData, 'SCOPData'):
        from Bio.Data import PDBData as _PDBData
        _scop = _types.ModuleType('Bio.Data.SCOPData')
        _scop.protein_letters_3to1 = dict(getattr(_PDBData, 'protein_letters_3to1_extended', _PDBData.protein_letters_3to1))
        _BioData.SCOPData = _scop
        sys.modules['Bio.Data.SCOPData'] = _scop
except Exception:
    pass
import pandas as pd  # noqa: E402
import torch  # noqa: E402

_vram_frac = os.environ.get('ESM_MSR_VRAM_FRACTION')
if _vram_frac and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(_vram_frac))

import misc  # noqa: E402  (upstream)
from data import SeqDetDatatset, protein_collate_fn, get_dense_mut_infos  # noqa: E402
from engine_train import mem_inputs_to_device  # noqa: E402
from main_train import get_args_parser  # noqa: E402
from modeling.mutate_everything import MutateEverything  # noqa: E402

EXTERNAL_E = ['s669', 'ssym', 'q3421', 'k3822', 'ptmul']           # data/external_test_feb
EXTERNAL_A = ['s571', 's783', 's2648', 's8754']                    # data/additional_test_march
DMS = ['DLG4_HUMAN_Faure_2021_binding_domain', 'GRB2_HUMAN_Faure_2021_binding_domain', 'MYO_HUMAN_Kung_2025_display']


def resolve_sets(sets, split_name):
    """--sets (group names and/or single set names) -> the list of input CSVs."""
    root = Path(ME_DIR) / 'data'
    tsu = lambda n: root / (split_name or '-') / 'mutations' / f'{split_name}_{n}.csv'      # unused without a split_name (main checks)
    one = {**{n: root / 'external_test_feb' / 'mutations' / f'{n}.csv' for n in EXTERNAL_E},
           **{n: root / 'additional_test_march' / 'mutations' / f'{n}.csv' for n in EXTERNAL_A},
           's461': root / 's461' / 'mutations' / 's461.csv',
           'm1261': root / 'm1261' / 'mutations' / 'm1261.csv',
           **{n: tsu(n) for n in ('val', 'valfull', 'test', 'testcomp')},
           **{n: root / 'dms_oct06' / 'mutations' / f'{n}.csv' for n in DMS},
           'domainome': root / 'domainome_oct06' / 'mutations' / 'domainome.csv',
           **{p.stem: p for p in (root / 'pgym_oct06' / 'mutations').glob('*.csv')},
           **{p.stem: p for p in (root / 'mgnify_me' / 'mutations').glob('*.csv')}}      # a ProteinGym DMS by id; rocklin_denovo, mgnify_NNN
    groups = {'tsuboyama': [tsu(n) for n in ('val', 'test', 'testcomp')],
              'external': [one[n] for n in EXTERNAL_E + EXTERNAL_A + ['s461']],
              'dms': [one[n] for n in DMS], 'domainome': [one['domainome']],
              'pgym': sorted((root / 'pgym_oct06' / 'mutations').glob('*.csv')),
              'rocklin': [root / 'mgnify_me' / 'mutations' / 'rocklin_denovo.csv'],
              'mgnify': sorted((root / 'mgnify_me' / 'mutations').glob('mgnify_*.csv'))}      # prepare/build_mgnify_me_data.py
    groups['all'] = groups['tsuboyama'] + groups['external'] + groups['dms'] + groups['domainome'] + groups['pgym']
    out = []
    for s in [x.strip() for x in sets.split(',') if x.strip()]:
        if s in groups:
            out += groups[s]
        elif s in one:
            out.append(one[s])
        else:
            sys.exit(f"unknown set '{s}' (groups: {sorted(groups)}; sets: {sorted(one)})")
    missing = [str(p) for p in out if not Path(p).exists()]
    if missing:
        sys.exit(f'missing inputs (prepare/build_*_me_data.py writes them): {missing[:5]}{" ..." if len(missing) > 5 else ""}')
    return out


def filter_mutants(path, mutants, out_dir, max_proteins=0):
    """The input CSV restricted to the rows --mutants asks for and, for a smoke test, to the first `max_proteins` proteins
    (written under out_dir/inputs), or the CSV itself when neither applies."""
    if mutants == 'both' and not max_proteins:
        return str(path)
    df = pd.read_csv(path, low_memory=False)
    if max_proteins:
        df = df[df['pdb_id'].isin(list(dict.fromkeys(df['pdb_id']))[:max_proteins])]
    multi = df['mut_info'].astype(str).str.contains(':')
    df = df if mutants == 'both' else (df[~multi] if mutants == 'single' else df[multi])
    # upstream finds <set>/fasta and <set>/msa next to the <set>/mutations directory the CSV is in, so the copy gets the same
    # layout, with the fasta and msa directories linked to the originals
    src_root = Path(path).resolve().parent.parent
    root = Path(out_dir) / 'inputs' / src_root.name
    (root / 'mutations').mkdir(parents=True, exist_ok=True)
    for sub in ('fasta', 'msa'):
        if (src_root / sub).exists() and not (root / sub).exists():
            (root / sub).symlink_to(src_root / sub)
    dest = root / 'mutations' / f'{Path(path).stem}.{mutants}{f".first{max_proteins}" if max_proteins else ""}.csv'
    df.to_csv(dest, index=False)
    return str(dest)


def _is_oom(e):
    # torch.cuda.OutOfMemoryError exists from torch 1.13; ME's torch 1.12 raises a plain RuntimeError with the message, and
    # naming the missing class here turned every exception of the forward pass into an AttributeError
    oom_class = getattr(torch.cuda, 'OutOfMemoryError', None)
    return (oom_class is not None and isinstance(e, oom_class)) or (isinstance(e, RuntimeError) and 'out of memory' in str(e).lower())


@torch.no_grad()      # upstream's engine_train.evaluate is decorated; without it the forward keeps its autograd graph (18 GB at L = 66)
def predict(model, dl, device, args, tracker=None, failed=None):
    """The prediction half of engine_train.evaluate, verbatim, with the metric call removed.

    Resource tracking (batch size 1, so a batch is one protein): fetching the batch (the dataset's featurization, MSAs
    included) is a `load` scope; moving it to the GPU, the model forward and turning the dense output into per-mutation
    scores are phases of that protein's `protein` scope. The model predicts every single and double of the protein in
    one pass whatever subset is asked for, so the cost is per protein, not per variant.

    A protein that runs out of GPU memory (the dense pair head grows with length squared) does not end the set: its row is
    recorded with status error, its name is appended to `failed`, and the others go on. The October fork swallowed such an
    OOM silently (singles only, or NaN); here the caller reports the failures and the run exits non-zero."""
    tracker = tracker or resource_tracker.NullTracker()
    model.eval()
    all_preds = {}
    it = iter(dl)
    k = 0
    while True:
        k += 1
        try:
            with tracker.scope('load', f'batch{k}'):
                batch = next(it)
        except StopIteration:
            break
        try:
            with tracker.scope('protein', str(batch['pdb_ids'][0]), seq_len=len(batch['seqs'][0]),
                               batch_size=len(batch['seqs'])) as sc:
                all_preds.update(_predict_batch(model, batch, device, args, sc))
        except RuntimeError as e:
            if failed is None or not _is_oom(e):
                raise
            print(f"{batch['pdb_ids'][0]}: FAIL out of memory at length {len(batch['seqs'][0])}", flush=True)
            failed.append(str(batch['pdb_ids'][0]))
            batch = None
            torch.cuda.empty_cache()
    return all_preds


def _predict_batch(model, batch, device, args, sc):
    all_preds = {}
    with sc.phase('h2d'):
        x = mem_inputs_to_device(batch, device, args)
    batch['known_mask1'] = known_mask1 = batch['ddg_dense'] != 999
    batch['known_mask2'] = known_mask2 = batch['ddg_dense2'] != 999
    eval_single = known_mask1.any()
    eval_double = known_mask2.any()
    eval_list = 'mut_info_list' in batch and sum([len(y) for y in batch['mut_info_list']]) > 0
    batch['only_eval_single'] = eval_single and not eval_double and not eval_list
    batch['eval_list'] = eval_list
    with sc.phase('count'):      # the requested variants, so rows/s can be computed; its own phase so it can be excluded
        sc.note(n_rows=int(known_mask1.sum().item() + known_mask2.sum().item()
                           + (sum(len(y) for y in batch['mut_info_list']) if eval_list else 0)))

    with sc.phase('forward'):
        pred_dict = model(x, batch)
    pr1 = pred_dict['mut1_ddg']
    pr2 = pred_dict.get('mut2_ddg', None)

    with sc.phase('extract'):
        for b in range(len(x)):
            pdb_id = batch['pdb_ids'][b]
            seq = batch['seqs'][b]
            muts, scores = [], []
            if eval_list:
                muts.append(np.array(batch['mut_info_list'][b]))
                scores.append(-pred_dict['pr_ddgs_list'][b].detach().cpu().numpy())
            if eval_double:
                # same entries, same order as get_dense_double_mut_infos(seq)[keep & valid_mask], but the mut_info
                # strings are built only for the kept entries: the dense list has (L*20)^2 strings (237M at L=770)
                singles = np.array(get_dense_mut_infos(seq))
                pos = np.repeat(np.arange(1, len(seq) + 1), 20)
                sel = np.flatnonzero(known_mask2[b].flatten().cpu().numpy())
                i, j = np.divmod(sel, len(singles))
                valid = pos[i] < pos[j]
                sel, i, j = sel[valid], i[valid], j[valid]
                muts.append(np.char.add(np.char.add(singles[i], ':'), singles[j]))
                scores.append(-pr2[b].flatten()[torch.from_numpy(sel).to(pr2.device)].detach().cpu().numpy())
            if eval_single:
                mutations = np.array(get_dense_mut_infos(seq))
                pr_ddgs = pr1[b].flatten()
                keep = known_mask1[b].flatten().cpu().numpy()
                muts.append(mutations[keep])
                scores.append(-pr_ddgs[keep].detach().cpu().numpy())
            all_preds[pdb_id] = {'mutations': np.concatenate(muts), 'scores': np.concatenate(scores)}
    return all_preds


def main(args):
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        sys.exit('mutate_everything_inference.py is a single-process script (WORLD_SIZE > 1 would repeat every set on every rank)')
    # a single process: under Slurm upstream's init_distributed_mode would take SLURM_PROCID as a rank and wait for peers
    slurm_procid = os.environ.pop('SLURM_PROCID', None)
    misc.init_distributed_mode(args)
    if slurm_procid is not None:
        os.environ['SLURM_PROCID'] = slurm_procid
    device = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    tracker = resource_tracker.Tracker.from_args(
        args, label='mutate_everything', default_dir=os.path.join(args.output_dir, 'resources'),
        meta={'model': 'MutateEverything', 'resume': os.path.basename(str(args.resume)), 'backbone': args.backbone,
              'seed': args.seed, 'dtype': 'fp32', 'batch_size': 1, 'dataloader_workers': 0, 'mutants': args.mutants,
              'sets': args.sets})
    failed, oom_failed = [], []
    try:
        with tracker.stage('model_load'):
            model = MutateEverything(args)
            alphabet = model.backbone.get_alphabet()
            model.to(args.device)
            misc.load_model(args, model, None, None)
        fast_runner = None
        if getattr(args, 'fast_batched', False):
            import fast_me_batched
            trunk_dt = fast_me_batched.resolve_trunk_dtype(args.trunk_dtype)
            print(
                f"[FAST-ME] Enabled fast batched mode: batch_size={args.fast_batch_size}, "
                f"num_workers={args.fast_num_workers}, trunk_dtype={trunk_dt}, compile={args.compile}",
                flush=True,
            )
            fast_runner = fast_me_batched.FastMERunner(
                model, trunk_dtype=trunk_dt, use_compile=args.compile
            )
        for path in resolve_sets(args.sets, args.split_name):
            name = os.path.basename(str(path)).replace('.csv', '')
            dest = os.path.join(args.output_dir, f'results_{name}.csv')
            if args.skip_existing and os.path.exists(dest):
                print(f'{name}: SKIP (results exist)', flush=True)
                continue
            if fast_runner is not None:
                try:
                    fast_me_batched.run_fast_set(
                        fast_runner,
                        path,
                        dest,
                        device,
                        args,
                        mutants=args.mutants,
                        batch_size=args.fast_batch_size,
                        num_workers=args.fast_num_workers,
                        max_proteins=args.max_proteins,
                        trim_msa=not args.no_trim_msa,
                    )
                except Exception as e:
                    if not args.continue_on_error:
                        raise
                    print(f'{name}: FAIL {type(e).__name__}: {str(e)[:300]}', flush=True)
                    failed.append(name)
                    torch.cuda.empty_cache()
                continue
            with tracker.scope('dataset', name) as ds_scope:
                ds = SeqDetDatatset(filter_mutants(path, args.mutants, args.output_dir, args.max_proteins), args, train=False)
                ds_scope.note(n_proteins=len(ds))
                collate_fn = partial(protein_collate_fn, alphabet=alphabet, args=args)
                # num_workers=0: the batch is featurized in this process, so its CPU and RAM show up in the `load` scopes
                dl = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=collate_fn, shuffle=False, num_workers=0)
                try:
                    preds = predict(model, dl, device, args, tracker, oom_failed)
                except Exception as e:           # one set that does not fit (the AF2 trunk is uncropped) must not end the run
                    if not args.continue_on_error:
                        raise
                    print(f'{name}: FAIL {type(e).__name__}: {str(e)[:300]}', flush=True)
                    failed.append(name)
                    torch.cuda.empty_cache()
                    ds_scope.note(failed=f'{type(e).__name__}')
                    continue
                if not preds:        # a set with no requested rows (ptmul has no singles) or one whose every protein ran out of memory
                    print(f'{name}: no predictions ({"no requested rows" if len(ds) == 0 else "every protein failed"})', flush=True)
                    ds_scope.note(empty='yes')
                    continue
                out = pd.concat([pd.DataFrame({'pdb_id': pdb_id, 'mut_info': p['mutations'], 'scores': p['scores']})
                                 for pdb_id, p in preds.items()])
                out['ddg_pred'] = -out['scores']
                out.to_csv(dest, index=False)
                print(f'{name}: {len(out)} predictions -> {dest}', flush=True)
    finally:
        tracker.close()
    if failed or oom_failed:      # --continue_on_error keeps the run going, but the job must not look like a success
        sys.exit(f'{len(failed)} set(s) failed: {", ".join(failed)}; {len(oom_failed)} protein(s) out of memory: {", ".join(oom_failed[:8])}')


if __name__ == '__main__':
    p = get_args_parser()
    # the recipe the corrected baselines were evaluated with
    p.set_defaults(backbone='af', finetune_backbone='models/finetuning_ptm_2.pt', batch_size=1, eval=True, disable_wandb=True)
    p.add_argument('--sets', default='all', help='all | tsuboyama | external | dms | domainome | pgym | rocklin | mgnify | comma-separated set names')
    p.add_argument('--split_name', default=None, help='the Tsuboyama tables directory under data/ (build_mutate_everything_data.py --name); '
                   'needed for --sets all, tsuboyama, val, valfull, test, testcomp')
    p.add_argument('--tsuboyama_split', default=None, help='the split data/<split_name> must have been built from (checked against its variant.json)')
    p.add_argument('--mutants', choices=['single', 'multi', 'both'], default='both',
                   help='which rows of each set to request (single: no doubles, so the pair head is skipped)')
    p.add_argument('--max_proteins', type=int, default=0, help='smoke test: only the first N proteins of every set (0 = all)')
    p.add_argument('--skip_existing', action='store_true', help='skip a set whose results_<set>.csv exists (resumable ProteinGym)')
    p.add_argument('--continue_on_error', action='store_true', help='log a failing set (e.g. too long for the GPU) and go on')
    p.add_argument('--fast_batched', action='store_true', help='enable fast cross-scaffold batched AlphaFold + sparse multi-decoder + multi-worker DataLoader')
    p.add_argument('--fast_batch_size', type=int, default=32, help='cross-scaffold batch size under --fast_batched')
    p.add_argument('--fast_num_workers', type=int, default=6, help='CPU DataLoader workers under --fast_batched')
    p.add_argument('--trunk_dtype', choices=['auto', 'bf16', 'fp32'], default='auto', help='Evoformer+ExtraMSA dtype under --fast_batched')
    p.add_argument('--compile', action='store_true', help='enable shared torch.compile on EvoformerBlock & ExtraMSABlock (PyTorch 2.x)')
    p.add_argument('--no_trim_msa', action='store_true', help='disable dynamic MSA zero-row trimming under --fast_batched')
    resource_tracker.add_tracking_args(p)
    a = p.parse_args()
    if not a.split_name and {x.strip() for x in a.sets.split(',')} & {'all', 'tsuboyama', 'val', 'valfull', 'test', 'testcomp'}:
        p.error('--sets with Tsuboyama tables needs --split_name')
    if a.split_name:
        paths.check_split(Path(ME_DIR) / 'data' / a.split_name, a.tsuboyama_split)
    a.output_dir = Path(a.output_dir)
    main(a)
