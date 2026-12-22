#!/usr/bin/env python3
"""Run fast batched MutateEverything across all 91 tarred MGnify shards using /dev/shm RAM staging.

Loads the model and compiles EvoformerBlock/ExtraMSABlock ONCE per run, extracts each
mgnify_NNN.tar.gz (~300 MB) into /dev/shm (RAM tmpfs) in ~1.5s, runs FastMERunner,
writes atomic results_mgnify_NNN.csv, and cleans up /dev/shm immediately.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

ME_DIR = os.environ.get(
    "MUTATE_EVERYTHING_DIR",
    os.path.expanduser("~/software/MutateEverything"),
)
os.chdir(ME_DIR)
sys.path.insert(0, ME_DIR)
if os.path.isdir(os.path.join(ME_DIR, "openfold", "openfold")):
    sys.path.insert(0, os.path.join(ME_DIR, "openfold"))

import numpy as np
for _alias, _builtin in (("object", object), ("int", int), ("float", float), ("bool", bool), ("str", str)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)
try:
    import types as _types
    import Bio.Data as _BioData
    if not hasattr(_BioData, "SCOPData"):
        from Bio.Data import PDBData as _PDBData
        _scop = _types.ModuleType("Bio.Data.SCOPData")
        _scop.protein_letters_3to1 = dict(getattr(_PDBData, "protein_letters_3to1_extended", _PDBData.protein_letters_3to1))
        _BioData.SCOPData = _scop
        sys.modules["Bio.Data.SCOPData"] = _scop
except Exception:
    pass

import torch

_vram_frac = os.environ.get("ESM_MSR_VRAM_FRACTION")
if _vram_frac and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(_vram_frac))

import misc
from main_train import get_args_parser
from modeling.mutate_everything import MutateEverything
import fast_me_batched


def parse_args():
    ap = argparse.ArgumentParser(description="Run fast batched ME across tarred MGnify shards in /dev/shm.")
    ap.add_argument("--resume", required=True, help="Path to MutateEverything checkpoint (.pth)")
    ap.add_argument("--output_dir", required=True, help="Output directory for results_mgnify_NNN.csv")
    ap.add_argument("--tar_shard_dir", required=True, help="Directory holding mgnify_000.tar.gz .. mgnify_090.tar.gz")
    ap.add_argument("--mutants", choices=["single", "multi", "both"], default="both")
    ap.add_argument("--start_shard", type=int, default=0)
    ap.add_argument("--end_shard", type=int, default=90, help="Inclusive end shard index (default 90)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--trunk_dtype", choices=["auto", "bf16", "fp32"], default="auto")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no_trim_msa", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shm_root", default="/dev/shm/me_mgnify_work")
    ap.add_argument("--wait_for_tar_timeout", type=int, default=3600, help="Seconds to wait for downloader per shard")
    return ap.parse_args()


def main():
    cli = parse_args()
    t_start_all = time.perf_counter()
    wall_start_str = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"=== [FAST-ME TARRED MGNIFY] Started at {wall_start_str} ===", flush=True)
    print(f"  ckpt={cli.resume} | out={cli.output_dir} | mutants={cli.mutants} | shards={cli.start_shard}..{cli.end_shard}", flush=True)
    print(f"  BS={cli.batch_size} | workers={cli.num_workers} | trunk_dtype={cli.trunk_dtype} | compile={cli.compile}", flush=True)

    # Build upstream args object
    p = get_args_parser()
    p.set_defaults(
        backbone="af",
        finetune_backbone="models/finetuning_ptm_2.pt",
        batch_size=1,
        eval=True,
        disable_wandb=True,
    )
    me_args = p.parse_args(["--resume", cli.resume, "--output_dir", cli.output_dir, "--seed", str(cli.seed)])
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)

    device = torch.device("cuda")
    t_load0 = time.perf_counter()
    model = MutateEverything(me_args)
    model.to(device)
    misc.load_model(me_args, model, None, None)
    trunk_dt = fast_me_batched.resolve_trunk_dtype(cli.trunk_dtype)
    runner = fast_me_batched.FastMERunner(model, trunk_dtype=trunk_dt, use_compile=cli.compile)
    print(f"[FAST-ME] Model ready in {time.perf_counter()-t_load0:.1f}s (trunk_dtype={trunk_dt})", flush=True)

    out_dir = Path(cli.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_dir = Path(cli.tar_shard_dir)
    shm_root = Path(cli.shm_root)

    shard_indices = list(range(cli.start_shard, cli.end_shard + 1))
    times_done: list[float] = []
    n_run = 0

    for idx_pos, s_idx in enumerate(shard_indices):
        name = f"mgnify_{s_idx:03d}"
        dest = out_dir / f"results_{name}.csv"
        if cli.skip_existing and dest.is_file() and dest.stat().st_size > 1000:
            print(f"[FAST-ME] {name}: SKIP (exists, {dest.stat().st_size} bytes)", flush=True)
            continue

        tar_path = tar_dir / f"{name}.tar.gz"
        waited = 0
        while not tar_path.is_file():
            if waited == 0:
                print(f"[FAST-ME] Waiting for {tar_path} ...", flush=True)
            if waited >= cli.wait_for_tar_timeout:
                raise TimeoutError(f"Timed out waiting for {tar_path} after {waited}s")
            time.sleep(5)
            waited += 5

        work_dir = shm_root / f"{name}_{os.getpid()}"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        t_sh0 = time.perf_counter()
        try:
            # Fast unpack into /dev/shm RAM
            subprocess.run(
                ["tar", "-xzf", str(tar_path), "-C", str(work_dir)],
                check=True,
            )
            t_ext = time.perf_counter() - t_sh0
            csv_path = work_dir / "mutations" / f"{name}.csv"
            fast_me_batched.run_fast_set(
                runner,
                csv_path,
                dest,
                device,
                me_args,
                mutants=cli.mutants,
                batch_size=cli.batch_size,
                num_workers=cli.num_workers,
                trim_msa=not cli.no_trim_msa,
            )
            dt_sh = time.perf_counter() - t_sh0
            n_run += 1
            # Exclude cold-compile first shard from steady-state ETA average once >=2 shards done
            times_done.append(dt_sh)
            steady = times_done[1:] if (cli.compile and len(times_done) > 1) else times_done
            avg_s = sum(steady) / len(steady)
            rem = sum(
                1 for j in shard_indices[idx_pos + 1:]
                if not (cli.skip_existing and (out_dir / f"results_mgnify_{j:03d}.csv").is_file())
            )
            eta_min = rem * avg_s / 60.0
            total_el = (time.perf_counter() - t_start_all) / 60.0
            print(
                f"[PROGRESS] {name} DONE in {dt_sh/60:.2f} min (extract={t_ext:.1f}s) | "
                f"elapsed={total_el:.1f} min | steady_avg={avg_s/60:.2f} min/shard | "
                f"remaining={rem} shards -> ETA {eta_min/60:.2f} hr",
                flush=True,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    total_sec = time.perf_counter() - t_start_all
    wall_end_str = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    print(
        f"=== [FAST-ME TARRED MGNIFY COMPLETE] {n_run} shards run | "
        f"start={wall_start_str} | end={wall_end_str} | "
        f"total={total_sec/60:.2f} min ({total_sec/3600:.2f} hr) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
