#!/usr/bin/env python3
"""Multi-cluster priority-ordered distributed evaluator for ESM-MSR ablation triplicates.

Distributes full triplicate benchmark evaluations automatically across three compute targets
as GPUs become available:
  1. ``local``  — local RTX 5090 (32 GiB VRAM, 1 slot; enforces nvidia-smi + ps occupancy guardrail)
  2. ``subhak`` — subhak-gpu.uwaterloo.ca gpu4 (4x RTX A4500 20 GiB, up to 4 slots)
  3. ``fir``    — fir.alliancecan.ca def-skal MIG H100 (2g.20gb / 3g.40gb, up to 6 slots; 1-inode tarballs -> $SLURM_TMPDIR)

Priority order (7 -> 1, exact reverse of the ablation inventory):
  1. FINAL_p0_last4
  2. FINAL_p0_r1a2
  3. FINAL_p0_qkv_outproj
  4. FINAL_p0_seqonly
  5. FINAL_p0_bestabl
  6. FINAL_p0_plddt1
  7. FINAL_p0_plddt_infer

Benchmark tiers (each evaluated across seeds s1, s2, s3):
  - Tier 1 (Core + MGnify, canonical peer-ablation suite):
      * ``gamut``   : External 12 + DMS 3 + Domainome (WT-only) + MegaScale (splits_oct06_capped val/test)
      * ``pgym_wt`` : ProteinGym WT (217 assays; 20 GiB GPUs finish 213/217, then 32+ GiB GPUs auto-backfill the remaining 4)
      * ``rocklin`` : Rocklin de novo (209,818 variants)
      * ``mgnify``  : Full MGnify (766,790 variants)
  - Tier 2 (ProteinGym Multi WT+MT, queued automatically after Tier 1):
      * ``pgym_comb`` : ProteinGym Multi (69 multi-mutant assays, full WT+MT)

All completed outputs are automatically harvested (rsynced) back into canonical local directories:
  - ``<MSR_ROOT>/final_bench/predictions/<dataset>/final_checkpoints/<fam>/s<seed>/``
  - ``<MSR_ROOT>/final_pgym_wt/<fam>/s<seed>/``
  - ``<MSR_ROOT>/final_mgnify/<fam>/s<seed>/{rdenovo,all}/``
  - ``<MSR_ROOT>/final_pgym_comb/<fam>/s<seed>/``

Usage:
  python analysis/scoring/distributed_eval.py status
  python analysis/scoring/distributed_eval.py tick [--dry_run] [--tiers 1,2] [--targets local,subhak,fir]
  python analysis/scoring/distributed_eval.py daemon --interval 300 [--tiers 1,2]
  python analysis/scoring/distributed_eval.py harvest
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Canonical priority order & benchmark specification
# ---------------------------------------------------------------------------

DEFAULT_FAMILIES: list[str] = [
    "FINAL_p0_last4",        # Priority 1 (#7 reversed)
    "FINAL_p0_r1a2",         # Priority 2 (#6)
    "FINAL_p0_qkv_outproj",  # Priority 3 (#5)
    "FINAL_p0_seqonly",      # Priority 4 (#4)
    "FINAL_p0_bestabl",      # Priority 5 (#3)
    "FINAL_p0_plddt1",       # Priority 6 (#2)
    "FINAL_p0_plddt_infer",  # Priority 7 (#1)
]

SEEDS: tuple[int, ...] = (1, 2, 3)

# Benchmarks ordered within each tier
TIER1_BENCHMARKS: tuple[str, ...] = ("gamut", "pgym_wt", "rocklin", "mgnify")
TIER2_BENCHMARKS: tuple[str, ...] = ("pgym_comb",)
ALL_BENCHMARKS: tuple[str, ...] = TIER1_BENCHMARKS + TIER2_BENCHMARKS
LOCAL_LIGHT_BENCHMARKS: tuple[str, ...] = ("mgnify", "rocklin")

GAMUT_REQUIRED_DATASETS: tuple[str, ...] = (
    "splits_oct06_capped-val",
    "splits_oct06_capped-test",
    "domainome",
    "s2648",
    "s461",
    "s571",
    "s669",
    "s783",
    "s8754",
    "ssym",
    "q3421",
    "k2369",
    "k3822",
    "PTMUL",
    "ptmuld",
    "DLG4_HUMAN_Faure_2021_binding_domain",
    "GRB2_HUMAN_Faure_2021_binding_domain",
    "MYO_HUMAN_Kung_2025_display",
)

PGYM_WT_FULL_COUNT = 217
PGYM_WT_20GB_COUNT = 213
PGYM_COMB_FULL_COUNT = 69

# Paths (overridable via environment for testing)
MSR_ROOT = Path(os.environ.get("MSR_ROOT", "/home/sareeves/playground/esm-msr-devel")).expanduser()
REPO_DIR = Path(os.environ.get("MSR_REPO_DIR", MSR_ROOT / "repo")).expanduser()
LOCAL_PY = os.environ.get("MSR_LOCAL_PY", "/home/sareeves/miniconda3/envs/msr_venv/bin/python")
LOCAL_STRUCTURES = os.environ.get("MSR_LOCAL_STRUCTURES", "/home/sareeves/software/esm-msr/data/structures")
LOCAL_PGYM_DIR = os.environ.get("MSR_LOCAL_PGYM_DIR", str(MSR_ROOT / "pgym_inputs"))
LOCAL_MGNIFY_DIR = os.environ.get("MSR_LOCAL_MGNIFY_DIR", str(REPO_DIR / "data" / "mgnify"))
LOCAL_MGNIFY_TABLE = os.environ.get("MSR_LOCAL_MGNIFY_TABLE", str(REPO_DIR / "data" / "mgnify" / "mgnify_mapped.csv"))

SUBHAK_HOST = os.environ.get("MSR_SUBHAK_HOST", "sreeves@subhak-gpu.uwaterloo.ca")
SUBHAK_HOME = "/home/sreeves"
SUBHAK_ABLA_BASE = f"{SUBHAK_HOME}/esm-msr-devel/tmp/ablation_eval_nov21"
SUBHAK_MGN_BASE = f"{SUBHAK_HOME}/esm-msr-devel/tmp/mgnify_ablations"
SUBHAK_DIST_DIR = f"{SUBHAK_HOME}/esm-msr-devel/tmp/distributed_eval"

FIR_HOST = os.environ.get("MSR_FIR_HOST", "fir.alliancecan.ca")
FIR_SCRATCH = "/scratch/sareeves/esm-msr-devel"
FIR_REPO = f"{FIR_SCRATCH}/esm-msr"
FIR_BUNDLES = f"{FIR_SCRATCH}/eval_bundles"
FIR_CKPTS = f"{FIR_SCRATCH}/eval_ckpts"
FIR_RUNS = f"{FIR_SCRATCH}/eval_runs"
FIR_STRUCTURES = "/scratch/sareeves/esm-msr/data/structures"

STATE_DIR = MSR_ROOT / "distributed_eval"
STATE_FILE = STATE_DIR / "state.json"
LOGS_DIR = STATE_DIR / "logs"


@dataclass(frozen=True)
class EvalTask:
    family: str
    seed: int
    benchmark: str
    tier: int
    priority_idx: int

    @property
    def key(self) -> str:
        return f"{self.family}__s{self.seed}__{self.benchmark}"


# ---------------------------------------------------------------------------
# Helpers: atomic state, shell execution, local completion checks
# ---------------------------------------------------------------------------

def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_state(path: Path = STATE_FILE) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {"active": {}, "history": [], "failures": {}}


def run_cmd(cmd: list[str], timeout: int = 30, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def ssh_cmd(host: str, script: str, timeout: int = 30) -> subprocess.CompletedProcess:
    cmd = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, script]
    try:
        return run_cmd(cmd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr=f"ssh timeout after {timeout}s")


def count_pgym_csvs(d: Path) -> int:
    if not d.is_dir():
        return 0
    return sum(
        1
        for p in d.iterdir()
        if p.is_file() and p.suffix == ".csv" and p.name not in ("summary.csv", "manifest.csv") and p.stat().st_size > 100
    )


def local_benchmark_status(msr_root: Path, family: str, seed: int, benchmark: str) -> tuple[str, str]:
    """Return ``(status, detail)`` where status in ``{'done', 'partial', 'pending'}``."""
    if benchmark == "gamut":
        pred_root = msr_root / "final_bench" / "predictions"
        have = 0
        for ds in GAMUT_REQUIRED_DATASETS:
            d = pred_root / ds / "final_checkpoints" / family / f"s{seed}"
            if d.is_dir() and any(p.name.endswith("_predictions.csv") and p.stat().st_size > 100 for p in d.iterdir()):
                have += 1
        if have == len(GAMUT_REQUIRED_DATASETS):
            return "done", f"{have}/{len(GAMUT_REQUIRED_DATASETS)}"
        if have > 0:
            return "partial", f"{have}/{len(GAMUT_REQUIRED_DATASETS)}"
        return "pending", f"0/{len(GAMUT_REQUIRED_DATASETS)}"

    if benchmark == "pgym_wt":
        n = count_pgym_csvs(msr_root / "final_pgym_wt" / family / f"s{seed}")
        if n >= PGYM_WT_FULL_COUNT:
            return "done", f"{n}/{PGYM_WT_FULL_COUNT}"
        if n > 0:
            return "partial", f"{n}/{PGYM_WT_FULL_COUNT}"
        return "pending", f"0/{PGYM_WT_FULL_COUNT}"

    if benchmark == "rocklin":
        d = msr_root / "final_mgnify" / family / f"s{seed}" / "rdenovo"
        ok = (d / "predictions.csv.gz").is_file() and (d / "predictions.csv.gz").stat().st_size > 1000 and (d / "stats.csv").is_file()
        return ("done", "1/1") if ok else ("pending", "0/1")

    if benchmark == "mgnify":
        d = msr_root / "final_mgnify" / family / f"s{seed}" / "all"
        ok = (d / "predictions.csv.gz").is_file() and (d / "predictions.csv.gz").stat().st_size > 1000 and (d / "stats.csv").is_file()
        return ("done", "1/1") if ok else ("pending", "0/1")

    if benchmark == "pgym_comb":
        n = count_pgym_csvs(msr_root / "final_pgym_comb" / family / f"s{seed}")
        if n >= PGYM_COMB_FULL_COUNT:
            return "done", f"{n}/{PGYM_COMB_FULL_COUNT}"
        if n > 0:
            return "partial", f"{n}/{PGYM_COMB_FULL_COUNT}"
        return "pending", f"0/{PGYM_COMB_FULL_COUNT}"

    raise ValueError(f"Unknown benchmark: {benchmark}")


def build_task_queue(
    families: list[str] = DEFAULT_FAMILIES,
    seeds: tuple[int, ...] = SEEDS,
    tiers: tuple[int, ...] = (1, 2),
) -> list[EvalTask]:
    """Build priority-ordered list of tasks: Tier 1 (all families 7->1), then Tier 2 (all families 7->1)."""
    tasks: list[EvalTask] = []
    idx = 0
    for tier in sorted(set(tiers)):
        benches = TIER1_BENCHMARKS if tier == 1 else TIER2_BENCHMARKS
        for fam in families:
            for bench in benches:
                for seed in seeds:
                    tasks.append(EvalTask(family=fam, seed=seed, benchmark=bench, tier=tier, priority_idx=idx))
                    idx += 1
    return tasks


def needs_high_vram_backfill(msr_root: Path, task: EvalTask) -> bool:
    """True when ``pgym_wt`` already has >=213/217 assays (only the 4 >2500aa proteins remain -> need 32+ GiB GPU)."""
    if task.benchmark != "pgym_wt":
        return False
    n = count_pgym_csvs(msr_root / "final_pgym_wt" / task.family / f"s{task.seed}")
    return PGYM_WT_20GB_COUNT <= n < PGYM_WT_FULL_COUNT


# ---------------------------------------------------------------------------
# Target capacity & eligibility probing
# ---------------------------------------------------------------------------

def probe_local_capacity(max_slots: int = 1, max_light_slots: int = 2) -> dict[str, Any]:
    """Enforce GPU occupancy guardrail (BOTH nvidia-smi total VRAM/util AND ps -ef).

    Supports stacking up to ``max_light_slots`` (default 2) lightweight ``mgnify`` / ``rocklin``
    runs on the 32.6 GiB RTX 5090 (each uses ~8-13 GiB VRAM and ~20-35% GPU util), while keeping
    heavy tasks (``gamut``, ``pgym_wt``, ``pgym_comb``) strictly exclusive.
    """
    info: dict[str, Any] = {
        "target": "local",
        "reachable": True,
        "vram_gb": 32,
        "free_slots": 0,
        "allowed_benchmarks": None,
        "reason": "",
    }
    try:
        smi = run_cmd(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=10,
        )
        if smi.returncode != 0 or not smi.stdout.strip():
            info["reason"] = "nvidia-smi failed"
            return info
        parts = [p.strip() for p in smi.stdout.strip().splitlines()[0].split(",")]
        mem_used, mem_total, util = int(parts[0]), int(parts[1]), int(parts[2])
        info["mem_used_mib"] = mem_used
        info["mem_total_mib"] = mem_total
        info["gpu_util_pct"] = util

        ps = run_cmd(["ps", "-ef"], timeout=10)
        gpu_procs = [
            ln for ln in ps.stdout.splitlines()
            if ("esm_msr_testing.py" in ln or "esm_msr/training.py" in ln) and "grep" not in ln
        ]
        light_procs = [ln for ln in gpu_procs if "esm_msr_testing.py" in ln and "--mgnify" in ln]
        heavy_procs = [ln for ln in gpu_procs if ln not in light_procs]
        info["active_gpu_procs"] = len(gpu_procs)
        info["active_light_procs"] = len(light_procs)
        info["active_heavy_procs"] = len(heavy_procs)

        if heavy_procs:
            info["reason"] = f"{len(heavy_procs)} heavy local GPU worker(s) running ({mem_used}/{mem_total} MiB)"
            return info
        if len(light_procs) == 0:
            if mem_used >= 6500 or util >= 20:
                info["reason"] = f"GPU busy ({mem_used}/{mem_total} MiB, {util}% util)"
                return info
            info["free_slots"] = max(max_slots, max_light_slots)
            info["allowed_benchmarks"] = None  # any benchmark allowed on idle GPU
            info["reason"] = f"idle ({mem_used}/{mem_total} MiB, {util}% util; up to {max_light_slots}x mgnify/rocklin or 1x heavy)"
            return info
        if len(light_procs) < max_light_slots:
            if mem_used >= 20500:
                info["reason"] = f"{len(light_procs)} mgnify running but VRAM high ({mem_used}/{mem_total} MiB)"
                return info
            info["free_slots"] = max_light_slots - len(light_procs)
            info["allowed_benchmarks"] = set(LOCAL_LIGHT_BENCHMARKS)
            info["reason"] = f"{len(light_procs)}/{max_light_slots} mgnify/rocklin active ({mem_used}/{mem_total} MiB, {util}% util) -> {info['free_slots']} light slot(s) free"
            return info
        info["reason"] = f"{len(light_procs)}/{max_light_slots} local mgnify/rocklin workers full ({mem_used}/{mem_total} MiB, {util}% util)"
        return info
    except Exception as e:
        info["reason"] = f"probe error: {e}"
        return info


def probe_subhak_capacity(max_slots: int = 4) -> dict[str, Any]:
    """Probe subhak-gpu gpu4 free GPU slots via squeue (respects other users' jobs on gpu4)."""
    info: dict[str, Any] = {"target": "subhak", "reachable": False, "vram_gb": 20, "free_slots": 0, "reason": ""}
    r = ssh_cmd(SUBHAK_HOST, "squeue -h -w gpu4 -o '%i|%u|%t|%j'", timeout=20)
    if r.returncode != 0:
        info["reason"] = f"ssh/squeue error: {r.stderr.strip()}"
        return info
    info["reachable"] = True
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    running = [ln for ln in lines if "|R|" in ln]
    pending = [ln for ln in lines if "|PD|" in ln]
    occupied = len(running) + len(pending)
    free = max(0, max_slots - occupied)
    info["running_on_gpu4"] = len(running)
    info["pending_on_gpu4"] = len(pending)
    info["free_slots"] = free
    info["reason"] = f"gpu4 {len(running)} running, {len(pending)} pending (cap={max_slots})"
    return info


def probe_fir_capacity(max_slots: int = 6) -> dict[str, Any]:
    """Probe fir.alliancecan.ca queue depth and available 1-inode eval bundles."""
    info: dict[str, Any] = {
        "target": "fir",
        "reachable": False,
        "vram_gb": 40,
        "free_slots": 0,
        "bundles": set(),
        "reason": "",
    }
    cmd = (
        "echo '---SQ---'; squeue -h -u $USER -o '%i|%t|%j'; "
        f"echo '---BN---'; ls -1 {FIR_BUNDLES} 2>/dev/null || true"
    )
    r = ssh_cmd(FIR_HOST, cmd, timeout=20)
    if r.returncode != 0:
        info["reason"] = f"ssh/squeue error: {r.stderr.strip()}"
        return info
    info["reachable"] = True
    sq_part, _, bn_part = r.stdout.partition("---BN---")
    sq_lines = [ln.strip() for ln in sq_part.replace("---SQ---", "").splitlines() if ln.strip()]
    bundles = {ln.strip() for ln in bn_part.splitlines() if ln.strip()}
    info["bundles"] = bundles
    info["jobs_in_queue"] = len(sq_lines)
    free = max(0, max_slots - len(sq_lines))
    info["free_slots"] = free
    info["reason"] = f"fir {len(sq_lines)} jobs in queue (cap={max_slots}), bundles={sorted(bundles)}"
    return info


def target_supports_task(target_info: dict[str, Any], task: EvalTask, msr_root: Path) -> bool:
    """Return True if ``target_info`` can cleanly run ``task``."""
    t = target_info["target"]
    if not target_info.get("reachable", False) or target_info.get("free_slots", 0) <= 0:
        return False
    high_vram = needs_high_vram_backfill(msr_root, task)
    if t == "local":
        allowed = target_info.get("allowed_benchmarks")
        if allowed is not None and task.benchmark not in allowed:
            return False
        return True
    if t == "subhak":
        # 20 GiB A4500 cannot fit the 4 longest >2500aa ProteinGym proteins; leave backfill for local/fir
        if high_vram:
            return False
        return True
    if t == "fir":
        bundles = target_info.get("bundles", set())
        if task.benchmark == "gamut":
            return "domainome_bundle.tar.ready" in bundles
        if task.benchmark in ("pgym_wt", "pgym_comb"):
            return "pgym_bundle.tar.ready" in bundles
        if task.benchmark == "rocklin":
            return "rocklin_bundle.tar.ready" in bundles
        if task.benchmark == "mgnify":
            return "mgnify_bundle.tar.ready" in bundles
    return False


# ---------------------------------------------------------------------------
# Checkpoint staging helpers
# ---------------------------------------------------------------------------

def ensure_local_checkpoint(msr_root: Path, family: str, seed: int) -> Path:
    p = msr_root / "final_checkpoints" / family / f"s{seed}" / "best.ckpt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {p}")
    return p


def ensure_fir_checkpoint(msr_root: Path, family: str, seed: int) -> None:
    local_dir = msr_root / "final_checkpoints" / family / f"s{seed}"
    remote_dir = f"{FIR_CKPTS}/{family}/s{seed}"
    chk = ssh_cmd(FIR_HOST, f"test -s {remote_dir}/best.ckpt && test -s {remote_dir}/hparams.yaml && echo OK", timeout=20)
    if chk.returncode == 0 and "OK" in chk.stdout:
        return
    ssh_cmd(FIR_HOST, f"mkdir -p {remote_dir}", timeout=20)
    r = run_cmd(
        [
            "rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes",
            str(local_dir / "best.ckpt"),
            str(local_dir / "hparams.yaml"),
            f"{FIR_HOST}:{remote_dir}/",
        ],
        timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Failed to upload {family} s{seed} ckpt to fir: {r.stderr}")


def ensure_subhak_checkpoint(msr_root: Path, family: str, seed: int) -> None:
    chk = ssh_cmd(
        SUBHAK_HOST,
        f"test -e {SUBHAK_ABLA_BASE}/final_checkpoints/{family}/s{seed}/best.ckpt && "
        f"test -e {SUBHAK_MGN_BASE}/final_checkpoints/{family}/s{seed}/best.ckpt && echo OK",
        timeout=20,
    )
    if chk.returncode == 0 and "OK" in chk.stdout:
        return
    local_dir = msr_root / "final_checkpoints" / family / f"s{seed}"
    remote_src = f"{SUBHAK_HOME}/esm-msr-devel/runs_final_ablations/{family}_s{seed}/0"
    ssh_cmd(SUBHAK_HOST, f"mkdir -p {remote_src}", timeout=20)
    r = run_cmd(
        [
            "rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes",
            str(local_dir / "best.ckpt"),
            str(local_dir / "hparams.yaml"),
            f"{SUBHAK_HOST}:{remote_src}/",
        ],
        timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Failed to upload {family} s{seed} ckpt to subhak: {r.stderr}")
    ssh_cmd(
        SUBHAK_HOST,
        f"for B in {SUBHAK_ABLA_BASE} {SUBHAK_MGN_BASE}; do "
        f"mkdir -p $B/final_checkpoints/{family}/s{seed}; "
        f"ln -sfn {remote_src}/best.ckpt $B/final_checkpoints/{family}/s{seed}/best.ckpt; "
        f"ln -sfn {remote_src}/hparams.yaml $B/final_checkpoints/{family}/s{seed}/hparams.yaml; done",
        timeout=20,
    )


# ---------------------------------------------------------------------------
# Multi-mutant ProteinGym assay list helper
# ---------------------------------------------------------------------------

def get_pgym_multi_dms_csv(pgym_dir: str = LOCAL_PGYM_DIR) -> str:
    """Return comma-separated list of the 69 multi-mutant ProteinGym DMS IDs sorted smallest-first."""
    import glob
    import pandas as pd

    pg = sorted(f for f in glob.glob(os.path.join(pgym_dir, "*.csv")) if not f.endswith("manifest.csv"))
    out = []
    for fn in pg:
        s = pd.read_csv(fn, usecols=["mut_type_renumbered"])["mut_type_renumbered"].astype(str)
        if not s.str.contains(":").any():
            continue
        out.append((len(s), os.path.basename(fn)[:-4]))
    out.sort()
    return ",".join(x[1] for x in out)


# ---------------------------------------------------------------------------
# Dispatchers: local, subhak, fir
# ---------------------------------------------------------------------------

def dispatch_local(msr_root: Path, task: EvalTask, dry_run: bool = False) -> dict[str, Any]:
    ensure_local_checkpoint(msr_root, task.family, task.seed)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"local__{task.key}.log"
    done_marker = LOGS_DIR / f"local__{task.key}.done"
    if done_marker.exists():
        done_marker.unlink()

    abs_ckpt = str(msr_root / "final_checkpoints" / task.family / f"s{task.seed}" / "best.ckpt")
    env_block = f"""set -euo pipefail
export PYTHONPATH={shlex.quote(str(REPO_DIR / 'src'))}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd {shlex.quote(str(msr_root))}
"""
    script_py = str(REPO_DIR / "inference_scripts" / "esm_msr_testing.py")

    if task.benchmark == "gamut":
        stage_root = STATE_DIR / "local_stage" / task.key
        body = f"""mkdir -p {shlex.quote(str(stage_root))}
{LOCAL_PY} -u {shlex.quote(script_py)} \\
  --checkpoint {shlex.quote(abs_ckpt)} \\
  --split splits_oct06_capped \\
  --analysis_root {shlex.quote(str(stage_root))} \\
  --local_path_to_structures {shlex.quote(LOCAL_STRUCTURES)} \\
  --batch_mode auto --auto_batch_headroom 0.80 \\
  --no_resource_tracking --skip_reverse_domainome
{LOCAL_PY} - <<'PY_NORM'
import shutil
from pathlib import Path
src_preds = Path({repr(str(stage_root / 'predictions'))})
dst_preds = Path({repr(str(msr_root / 'final_bench' / 'predictions'))})
for ds_dir in src_preds.iterdir():
    if not ds_dir.is_dir():
        continue
    for csv in ds_dir.rglob('*_predictions.csv'):
        out_dir = dst_preds / ds_dir.name / 'final_checkpoints' / {repr(task.family)} / {repr(f's{task.seed}')}
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(csv, out_dir / csv.name)
PY_NORM
rm -rf {shlex.quote(str(stage_root))}
"""
    elif task.benchmark == "pgym_wt":
        out_dir = msr_root / "final_pgym_wt" / task.family / f"s{task.seed}"
        body = f"""mkdir -p {shlex.quote(str(out_dir))}
{LOCAL_PY} -u {shlex.quote(script_py)} \\
  --checkpoint {shlex.quote(abs_ckpt)} \\
  --split splits_oct06_capped \\
  --protein_gym --pgym_dir {shlex.quote(LOCAL_PGYM_DIR)} --pgym_out {shlex.quote(str(out_dir))} \\
  --analysis_root {shlex.quote(str(out_dir / 'analysis'))} \\
  --local_path_to_structures {shlex.quote(LOCAL_STRUCTURES)} \\
  --batch_mode auto --auto_batch_headroom 0.80 \\
  --no_resource_tracking --skip_reverse
"""
    elif task.benchmark in ("rocklin", "mgnify"):
        sub = "rdenovo" if task.benchmark == "rocklin" else "all"
        src_filter = "rocklin_denovo" if task.benchmark == "rocklin" else "mgnify"
        bs = 128 if task.benchmark == "rocklin" else 64
        out_dir = msr_root / "final_mgnify" / task.family / f"s{task.seed}" / sub
        body = f"""mkdir -p {shlex.quote(str(out_dir))}
{LOCAL_PY} -u {shlex.quote(script_py)} \\
  --checkpoint {shlex.quote(abs_ckpt)} \\
  --split splits_oct06_capped \\
  --local_path_to_structures {shlex.quote(LOCAL_STRUCTURES)} \\
  --mgnify --mgnify_dir {shlex.quote(LOCAL_MGNIFY_DIR)} --mgnify_table {shlex.quote(LOCAL_MGNIFY_TABLE)} \\
  --mgnify_out {shlex.quote(str(out_dir))} --mgnify_splits all --mgnify_sources {src_filter} \\
  --analysis_root {shlex.quote(str(out_dir / 'analysis'))} \\
  --batch_mode fixed --batch_size {bs} --no_resource_tracking
test -s {shlex.quote(str(out_dir / 'stats.csv'))} && test -s {shlex.quote(str(out_dir / 'predictions.csv.gz'))}
rm -rf {shlex.quote(str(out_dir / 'shards'))}
"""
    elif task.benchmark == "pgym_comb":
        out_dir = msr_root / "final_pgym_comb" / task.family / f"s{task.seed}"
        multi_dms = get_pgym_multi_dms_csv()
        body = f"""mkdir -p {shlex.quote(str(out_dir))}
{LOCAL_PY} -u {shlex.quote(script_py)} \\
  --checkpoint {shlex.quote(abs_ckpt)} \\
  --split splits_oct06_capped \\
  --protein_gym --pgym_dir {shlex.quote(LOCAL_PGYM_DIR)} --pgym_out {shlex.quote(str(out_dir))} \\
  --pgym_dms {shlex.quote(multi_dms)} \\
  --analysis_root {shlex.quote(str(out_dir / 'analysis'))} \\
  --local_path_to_structures {shlex.quote(LOCAL_STRUCTURES)} \\
  --batch_mode auto --auto_batch_headroom 0.80 \\
  --no_resource_tracking
"""
    else:
        raise ValueError(f"Unsupported benchmark: {task.benchmark}")

    runner = LOGS_DIR / f"run_local__{task.key}.sh"
    runner.write_text(f"#!/bin/bash\n{env_block}\n{body}\ntouch {shlex.quote(str(done_marker))}\n")
    runner.chmod(0o755)
    if dry_run:
        return {"target": "local", "job_id": "DRY_RUN", "log": str(log_path)}

    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            ["nohup", "bash", str(runner)],
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return {
        "target": "local",
        "job_id": str(proc.pid),
        "log": str(log_path),
        "done_marker": str(done_marker),
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def dispatch_subhak(msr_root: Path, task: EvalTask, dry_run: bool = False) -> dict[str, Any]:
    if not dry_run:
        ensure_subhak_checkpoint(msr_root, task.family, task.seed)
    job_name = f"de_{task.family.replace('FINAL_p0_', '')}_s{task.seed}_{task.benchmark[:4]}"[:22]
    time_lim = {
        "gamut": "06:00:00",
        "pgym_wt": "04:00:00",
        "rocklin": "04:00:00",
        "mgnify": "1-00:00:00",
        "pgym_comb": "3-00:00:00",
    }[task.benchmark]

    if task.benchmark == "gamut":
        cmd_body = f"/home/sreeves/esm-msr-devel/tmp/ablation_eval_nov21/run_one.sh {task.family} {task.seed} gamut_only"
    elif task.benchmark == "pgym_wt":
        cmd_body = f"/home/sreeves/esm-msr-devel/tmp/ablation_eval_nov21/run_one.sh {task.family} {task.seed} pgym_only"
    elif task.benchmark == "rocklin":
        cmd_body = f"/home/sreeves/esm-msr-devel/tmp/mgnify_ablations/run_mgnify_one_devel.sh {task.family} {task.seed} rocklin splits_oct06_capped"
    elif task.benchmark == "mgnify":
        cmd_body = f"/home/sreeves/esm-msr-devel/tmp/mgnify_ablations/run_mgnify_one_devel.sh {task.family} {task.seed} mgnify splits_oct06_capped"
    elif task.benchmark == "pgym_comb":
        multi_dms = get_pgym_multi_dms_csv()
        cmd_body = f"""export PYTHONPATH=/home/sreeves/esm-msr-devel/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd {SUBHAK_ABLA_BASE}
OUT={SUBHAK_ABLA_BASE}/final_pgym_comb/{task.family}/s{task.seed}
mkdir -p "$OUT"
/home/sreeves/.conda/envs/msr_venv/bin/python -u /home/sreeves/esm-msr-devel/inference_scripts/esm_msr_testing.py \\
  --checkpoint final_checkpoints/{task.family}/s{task.seed}/best.ckpt \\
  --split splits_oct06_capped --local_cluster \\
  --protein_gym --pgym_dir /home/sreeves/esm-msr-devel/pgym_inputs --pgym_out "$OUT" \\
  --pgym_dms {shlex.quote(multi_dms)} \\
  --analysis_root "$OUT/analysis" \\
  --local_path_to_structures /home/sreeves/software/esm-msr/data/structures \\
  --batch_mode auto --auto_batch_headroom 0.82 --no_resource_tracking
"""
    else:
        raise ValueError(f"Unsupported benchmark: {task.benchmark}")

    sbatch_content = f"""#!/bin/bash
#SBATCH -p sbatch
#SBATCH -w gpu4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=55G
#SBATCH --time={time_lim}
#SBATCH -J {job_name}
#SBATCH -o {SUBHAK_DIST_DIR}/logs/{task.key}-%j.out

set -euo pipefail
hostname
nvidia-smi
{cmd_body}
echo "=== DISTRIBUTED_EVAL DONE: {task.key} ==="
"""
    if dry_run:
        return {"target": "subhak", "job_id": "DRY_RUN"}

    remote_script = f"{SUBHAK_DIST_DIR}/sbatch/{task.key}.sbatch"
    sub = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", SUBHAK_HOST,
            f"mkdir -p {SUBHAK_DIST_DIR}/sbatch {SUBHAK_DIST_DIR}/logs && "
            f"cat > {remote_script} && chmod +x {remote_script} && sbatch --parsable {remote_script}",
        ],
        input=sbatch_content,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if sub.returncode != 0:
        raise RuntimeError(f"subhak sbatch failed for {task.key}: {sub.stderr}")
    jid = sub.stdout.strip().splitlines()[-1].strip()
    return {
        "target": "subhak",
        "job_id": jid,
        "remote_script": remote_script,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def dispatch_fir(msr_root: Path, task: EvalTask, dry_run: bool = False) -> dict[str, Any]:
    if not dry_run:
        ensure_fir_checkpoint(msr_root, task.family, task.seed)
    job_name = f"de_{task.family.replace('FINAL_p0_', '')}_s{task.seed}_{task.benchmark[:4]}"[:22]
    # Use 3g.40gb for pgym_wt (fits all 217/217!) & pgym_comb; 2g.20gb for gamut & rocklin/mgnify
    gpu_spec = (
        "nvidia_h100_80gb_hbm3_3g.40gb:1"
        if task.benchmark in ("pgym_wt", "pgym_comb")
        else "nvidia_h100_80gb_hbm3_2g.20gb:1"
    )
    cpus = 4 if "3g.40gb" in gpu_spec else 3
    mem = "40G" if "3g.40gb" in gpu_spec else "28G"
    time_lim = {
        "gamut": "04:00:00",
        "pgym_wt": "03:00:00",
        "rocklin": "03:00:00",
        "mgnify": "12:00:00",
        "pgym_comb": "1-00:00:00",
    }[task.benchmark]

    out_root = f"{FIR_RUNS}/{task.key}"
    # NOTE: checkpoint staged relative inside $SLURM_TMPDIR/work/final_checkpoints/{fam}/s{seed}/best.ckpt
    # so analysis_root produces identical relative folder hierarchy final_checkpoints/{fam}/s{seed}/!
    prep_ckpt = f"""WORK="$SLURM_TMPDIR/work"
mkdir -p "$WORK/final_checkpoints/{task.family}/s{task.seed}" "{out_root}"
ln -sfn "{FIR_CKPTS}/{task.family}/s{task.seed}/best.ckpt" "$WORK/final_checkpoints/{task.family}/s{task.seed}/best.ckpt"
ln -sfn "{FIR_CKPTS}/{task.family}/s{task.seed}/hparams.yaml" "$WORK/final_checkpoints/{task.family}/s{task.seed}/hparams.yaml"
cd "$WORK"
REL_CKPT="$WORK/final_checkpoints/{task.family}/s{task.seed}/best.ckpt"
"""

    if task.benchmark == "gamut":
        body = f"""mkdir -p "$SLURM_TMPDIR/domainome1"
tar -xf "{FIR_BUNDLES}/domainome_bundle.tar" -C "$SLURM_TMPDIR/domainome1"
sed "s|/home/sareeves/software/esm-msr/data/domainome1|$SLURM_TMPDIR/domainome1|g" \\
  "$SLURM_TMPDIR/domainome1/domainome_mapped_2026.csv" > "$SLURM_TMPDIR/domainome1/domainome_fir.csv"
export MSR_DOMAINOME_TABLE="$SLURM_TMPDIR/domainome1/domainome_fir.csv"

python -u "{FIR_REPO}/inference_scripts/esm_msr_testing.py" \\
  --checkpoint "$REL_CKPT" \\
  --split splits_oct06_capped \\
  --local_cluster \\
  --analysis_root "$SLURM_TMPDIR/final_bench_raw" \\
  --local_path_to_structures "{FIR_STRUCTURES}" \\
  --batch_mode auto --auto_batch_headroom 0.80 \\
  --no_resource_tracking --skip_reverse_domainome

python - <<'PY_NORM'
import os, shutil
from pathlib import Path
src_preds = Path(os.environ['SLURM_TMPDIR']) / 'final_bench_raw' / 'predictions'
dst_preds = Path(os.environ['SLURM_TMPDIR']) / 'final_bench' / 'predictions'
for ds_dir in src_preds.iterdir():
    if not ds_dir.is_dir():
        continue
    for csv in ds_dir.rglob('*_predictions.csv'):
        out_dir = dst_preds / ds_dir.name / 'final_checkpoints' / {repr(task.family)} / {repr(f's{task.seed}')}
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(csv, out_dir / csv.name)
PY_NORM
tar -cf "{out_root}/gamut_predictions.tar" -C "$SLURM_TMPDIR/final_bench" predictions
"""
    elif task.benchmark == "pgym_wt":
        body = f"""mkdir -p "$SLURM_TMPDIR/pgym" "$SLURM_TMPDIR/pgym_out"
tar -xf "{FIR_BUNDLES}/pgym_bundle.tar" -C "$SLURM_TMPDIR/pgym"
sed -i "s|/home/sareeves/playground/esm-msr-devel/ProteinGym|$SLURM_TMPDIR/pgym/ProteinGym|g" \\
  "$SLURM_TMPDIR/pgym/pgym_inputs/manifest.csv"

python -u "{FIR_REPO}/inference_scripts/esm_msr_testing.py" \\
  --checkpoint "$REL_CKPT" \\
  --split splits_oct06_capped \\
  --local_cluster \\
  --protein_gym \\
  --pgym_dir "$SLURM_TMPDIR/pgym/pgym_inputs" \\
  --pgym_out "$SLURM_TMPDIR/pgym_out" \\
  --analysis_root "$SLURM_TMPDIR/pgym_out/analysis" \\
  --local_path_to_structures "{FIR_STRUCTURES}" \\
  --batch_mode auto --auto_batch_headroom 0.80 \\
  --no_resource_tracking --skip_reverse

tar -cf "{out_root}/pgym_wt.tar" -C "$SLURM_TMPDIR/pgym_out" --exclude=analysis --exclude=resources .
"""
    elif task.benchmark == "rocklin":
        body = f"""mkdir -p "$SLURM_TMPDIR/mgnify" "$SLURM_TMPDIR/mgn_out"
tar -xf "{FIR_BUNDLES}/rocklin_bundle.tar" -C "$SLURM_TMPDIR/mgnify"

python -u "{FIR_REPO}/inference_scripts/esm_msr_testing.py" \\
  --checkpoint "$REL_CKPT" \\
  --split splits_oct06_capped \\
  --local_cluster \\
  --local_path_to_structures "{FIR_STRUCTURES}" \\
  --mgnify --mgnify_dir "$SLURM_TMPDIR/mgnify" --mgnify_table "$SLURM_TMPDIR/mgnify/mgnify_mapped.csv" \\
  --mgnify_out "$SLURM_TMPDIR/mgn_out" --mgnify_splits all --mgnify_sources rocklin_denovo \\
  --analysis_root "$SLURM_TMPDIR/mgn_out/analysis" \\
  --batch_mode fixed --batch_size 128 --no_resource_tracking

test -s "$SLURM_TMPDIR/mgn_out/stats.csv" && test -s "$SLURM_TMPDIR/mgn_out/predictions.csv.gz"
cp "$SLURM_TMPDIR/mgn_out/predictions.csv.gz" "$SLURM_TMPDIR/mgn_out/stats.csv" "{out_root}/"
"""
    elif task.benchmark == "mgnify":
        body = f"""mkdir -p "$SLURM_TMPDIR/mgnify" "$SLURM_TMPDIR/mgn_out"
tar -xf "{FIR_BUNDLES}/mgnify_bundle.tar" -C "$SLURM_TMPDIR/mgnify"

python -u "{FIR_REPO}/inference_scripts/esm_msr_testing.py" \\
  --checkpoint "$REL_CKPT" \\
  --split splits_oct06_capped \\
  --local_cluster \\
  --local_path_to_structures "{FIR_STRUCTURES}" \\
  --mgnify --mgnify_dir "$SLURM_TMPDIR/mgnify" --mgnify_table "$SLURM_TMPDIR/mgnify/mgnify_mapped.csv" \\
  --mgnify_out "$SLURM_TMPDIR/mgn_out" --mgnify_splits all --mgnify_sources mgnify \\
  --analysis_root "$SLURM_TMPDIR/mgn_out/analysis" \\
  --batch_mode fixed --batch_size 64 --no_resource_tracking

test -s "$SLURM_TMPDIR/mgn_out/stats.csv" && test -s "$SLURM_TMPDIR/mgn_out/predictions.csv.gz"
cp "$SLURM_TMPDIR/mgn_out/predictions.csv.gz" "$SLURM_TMPDIR/mgn_out/stats.csv" "{out_root}/"
"""
    elif task.benchmark == "pgym_comb":
        multi_dms = get_pgym_multi_dms_csv()
        body = f"""mkdir -p "$SLURM_TMPDIR/pgym" "$SLURM_TMPDIR/pgym_out"
tar -xf "{FIR_BUNDLES}/pgym_bundle.tar" -C "$SLURM_TMPDIR/pgym"
sed -i "s|/home/sareeves/playground/esm-msr-devel/ProteinGym|$SLURM_TMPDIR/pgym/ProteinGym|g" \\
  "$SLURM_TMPDIR/pgym/pgym_inputs/manifest.csv"

python -u "{FIR_REPO}/inference_scripts/esm_msr_testing.py" \\
  --checkpoint "$REL_CKPT" \\
  --split splits_oct06_capped \\
  --local_cluster \\
  --protein_gym \\
  --pgym_dir "$SLURM_TMPDIR/pgym/pgym_inputs" \\
  --pgym_out "$SLURM_TMPDIR/pgym_out" \\
  --pgym_dms {shlex.quote(multi_dms)} \\
  --analysis_root "$SLURM_TMPDIR/pgym_out/analysis" \\
  --local_path_to_structures "{FIR_STRUCTURES}" \\
  --batch_mode auto --auto_batch_headroom 0.80 \\
  --no_resource_tracking

tar -cf "{out_root}/pgym_comb.tar" -C "$SLURM_TMPDIR/pgym_out" --exclude=analysis --exclude=resources .
"""
    else:
        raise ValueError(f"Unsupported benchmark: {task.benchmark}")

    sbatch_content = f"""#!/bin/bash
#SBATCH --account=def-skal
#SBATCH --job-name={job_name}
#SBATCH --gpus={gpu_spec}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time_lim}
#SBATCH --output={FIR_RUNS}/logs/{task.key}-%j.out

set -euo pipefail
hostname
nvidia-smi

module --force purge
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.6 openmm/8.4.0 python/3.12
source "{FIR_REPO}/envs/esm-msr/bin/activate"

export PYTHONPATH="{FIR_REPO}/src:${{PYTHONPATH:-}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS={cpus}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

{prep_ckpt}
{body}
echo "=== DISTRIBUTED_EVAL DONE: {task.key} ==="
"""
    if dry_run:
        return {"target": "fir", "job_id": "DRY_RUN"}

    remote_script = f"{FIR_RUNS}/sbatch/{task.key}.sbatch"
    sub = subprocess.run(
        [
            "ssh", "-o", "BatchMode=yes", FIR_HOST,
            f"mkdir -p {FIR_RUNS}/sbatch {FIR_RUNS}/logs && "
            f"cat > {remote_script} && chmod +x {remote_script} && sbatch --parsable {remote_script}",
        ],
        input=sbatch_content,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if sub.returncode != 0:
        raise RuntimeError(f"fir sbatch failed for {task.key}: {sub.stderr}")
    jid = sub.stdout.strip().splitlines()[-1].strip()
    return {
        "target": "fir",
        "job_id": jid,
        "remote_script": remote_script,
        "out_root": out_root,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


# ---------------------------------------------------------------------------
# Active job polling & automatic result harvesting back to local canonical dirs
# ---------------------------------------------------------------------------

def check_active_job_state(claim: dict[str, Any]) -> str:
    """Return ``'running'``, ``'completed'``, or ``'failed'``."""
    target = claim["target"]
    jid = str(claim["job_id"])

    if target == "local":
        try:
            os.kill(int(jid), 0)
            return "running"
        except ProcessLookupError:
            marker = claim.get("done_marker")
            if marker and Path(marker).is_file():
                return "completed"
            return "failed"
        except PermissionError:
            return "running"

    host = SUBHAK_HOST if target == "subhak" else FIR_HOST
    r = ssh_cmd(host, f"squeue -h -j {jid} -o '%t' 2>/dev/null || true", timeout=20)
    if r.returncode != 0:
        return "running"  # transient SSH hiccup; don't drop claim
    if r.stdout.strip():
        return "running"
    # Not in squeue -> check sacct
    sa = ssh_cmd(host, f"sacct -j {jid} --format=State -n -P 2>/dev/null | head -n 1 || true", timeout=20)
    st = sa.stdout.strip().upper()
    if "COMPLETED" in st:
        return "completed"
    if any(k in st for k in ("RUNNING", "PENDING", "COMPLETING", "CONFIGURING")):
        return "running"
    return "failed"


def harvest_results(msr_root: Path, task: EvalTask, claim: dict[str, Any]) -> None:
    """Sync completed outputs from ``subhak`` or ``fir`` into canonical local directories."""
    target = claim["target"]
    if target == "local":
        return  # already wrote directly into canonical local dirs

    fam, seed, bench = task.family, task.seed, task.benchmark

    if target == "subhak":
        if bench == "gamut":
            # Rsync each dataset's final_checkpoints/{fam}/s{seed}/ folder
            for ds in GAMUT_REQUIRED_DATASETS:
                local_dst = msr_root / "final_bench" / "predictions" / ds / "final_checkpoints" / fam / f"s{seed}"
                local_dst.mkdir(parents=True, exist_ok=True)
                remote_src = f"{SUBHAK_HOST}:{SUBHAK_ABLA_BASE}/final_bench/predictions/{ds}/final_checkpoints/{fam}/s{seed}/"
                run_cmd(["rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes", remote_src, str(local_dst) + "/"], timeout=180)
        elif bench == "pgym_wt":
            local_dst = msr_root / "final_pgym_wt" / fam / f"s{seed}"
            local_dst.mkdir(parents=True, exist_ok=True)
            remote_src = f"{SUBHAK_HOST}:{SUBHAK_ABLA_BASE}/final_pgym_wt/{fam}/s{seed}/"
            run_cmd(["rsync", "-az", "--partial", "--exclude=analysis/", "--exclude=resources/", "-e", "ssh -o BatchMode=yes", remote_src, str(local_dst) + "/"], timeout=300)
        elif bench in ("rocklin", "mgnify"):
            sub = "rdenovo" if bench == "rocklin" else "all"
            local_dst = msr_root / "final_mgnify" / fam / f"s{seed}" / sub
            local_dst.mkdir(parents=True, exist_ok=True)
            remote_src = f"{SUBHAK_HOST}:{SUBHAK_MGN_BASE}/final_mgnify/{fam}/s{seed}/{sub}/"
            run_cmd(["rsync", "-az", "--partial", "--exclude=shards/", "--exclude=analysis/", "-e", "ssh -o BatchMode=yes", remote_src, str(local_dst) + "/"], timeout=300)
        elif bench == "pgym_comb":
            local_dst = msr_root / "final_pgym_comb" / fam / f"s{seed}"
            local_dst.mkdir(parents=True, exist_ok=True)
            remote_src = f"{SUBHAK_HOST}:{SUBHAK_ABLA_BASE}/final_pgym_comb/{fam}/s{seed}/"
            run_cmd(["rsync", "-az", "--partial", "--exclude=analysis/", "--exclude=resources/", "-e", "ssh -o BatchMode=yes", remote_src, str(local_dst) + "/"], timeout=600)
        return

    if target == "fir":
        out_root = claim.get("out_root", f"{FIR_RUNS}/{task.key}")
        with tempfile.TemporaryDirectory(prefix="fir_harvest_") as td:
            td_p = Path(td)
            if bench == "gamut":
                tar_local = td_p / "gamut_predictions.tar"
                r = run_cmd(["rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes", f"{FIR_HOST}:{out_root}/gamut_predictions.tar", str(tar_local)], timeout=300)
                if r.returncode == 0 and tar_local.is_file():
                    run_cmd(["tar", "-xf", str(tar_local), "-C", str(msr_root / "final_bench")], timeout=120, check=True)
                    ssh_cmd(FIR_HOST, f"rm -f {out_root}/gamut_predictions.tar", timeout=20)
            elif bench == "pgym_wt":
                tar_local = td_p / "pgym_wt.tar"
                local_dst = msr_root / "final_pgym_wt" / fam / f"s{seed}"
                local_dst.mkdir(parents=True, exist_ok=True)
                r = run_cmd(["rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes", f"{FIR_HOST}:{out_root}/pgym_wt.tar", str(tar_local)], timeout=300)
                if r.returncode == 0 and tar_local.is_file():
                    run_cmd(["tar", "-xf", str(tar_local), "-C", str(local_dst)], timeout=120, check=True)
                    ssh_cmd(FIR_HOST, f"rm -f {out_root}/pgym_wt.tar", timeout=20)
            elif bench in ("rocklin", "mgnify"):
                sub = "rdenovo" if bench == "rocklin" else "all"
                local_dst = msr_root / "final_mgnify" / fam / f"s{seed}" / sub
                local_dst.mkdir(parents=True, exist_ok=True)
                r = run_cmd(
                    ["rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes",
                     f"{FIR_HOST}:{out_root}/predictions.csv.gz", f"{FIR_HOST}:{out_root}/stats.csv", str(local_dst) + "/"],
                    timeout=300,
                )
                if r.returncode == 0:
                    ssh_cmd(FIR_HOST, f"rm -f {out_root}/predictions.csv.gz", timeout=20)
            elif bench == "pgym_comb":
                tar_local = td_p / "pgym_comb.tar"
                local_dst = msr_root / "final_pgym_comb" / fam / f"s{seed}"
                local_dst.mkdir(parents=True, exist_ok=True)
                r = run_cmd(["rsync", "-az", "--partial", "-e", "ssh -o BatchMode=yes", f"{FIR_HOST}:{out_root}/pgym_comb.tar", str(tar_local)], timeout=600)
                if r.returncode == 0 and tar_local.is_file():
                    run_cmd(["tar", "-xf", str(tar_local), "-C", str(local_dst)], timeout=180, check=True)
                    ssh_cmd(FIR_HOST, f"rm -f {out_root}/pgym_comb.tar", timeout=20)


# ---------------------------------------------------------------------------
# Orchestrator: harvest, tick, status, daemon
# ---------------------------------------------------------------------------

def harvest_all(msr_root: Path, state: dict[str, Any], tasks_by_key: dict[str, EvalTask], verbose: bool = True) -> int:
    """Poll all active claims, harvest completed ones, record failures. Returns number of finished claims."""
    finished = 0
    for key in list(state.get("active", {}).keys()):
        claim = state["active"][key]
        st = check_active_job_state(claim)
        if st == "running":
            continue
        task = tasks_by_key.get(key)
        if st == "completed" and task is not None:
            if verbose:
                print(f"[HARVEST] {key} completed on {claim['target']} (job {claim['job_id']}) -> syncing locally...", flush=True)
            try:
                harvest_results(msr_root, task, claim)
            except Exception as e:
                print(f"[HARVEST-WARN] {key} harvest error: {e}", flush=True)
                continue
            loc_st, loc_det = local_benchmark_status(msr_root, task.family, task.seed, task.benchmark)
            claim["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            claim["local_status"] = f"{loc_st} ({loc_det})"
            state.setdefault("history", []).append({"key": key, **claim})
            del state["active"][key]
            finished += 1
            if verbose:
                print(f"[HARVEST] {key} -> local={loc_st} ({loc_det})", flush=True)
        else:
            if verbose:
                print(f"[FAILED] {key} on {claim['target']} (job {claim['job_id']})", flush=True)
            claim["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            claim["local_status"] = "failed"
            state.setdefault("history", []).append({"key": key, **claim})
            fails = state.setdefault("failures", {})
            fails[key] = fails.get(key, 0) + 1
            del state["active"][key]
            finished += 1
    return finished


def pick_next_task_for_target(
    tasks: list[EvalTask],
    msr_root: Path,
    state: dict[str, Any],
    target_info: dict[str, Any],
    max_retries: int = 2,
) -> EvalTask | None:
    """Return the highest-priority pending/partial unclaimed task eligible for ``target_info``.

    Preserves strict ``(tier, family)`` priority order (7 -> 1), while routing within the
    same ``(tier, family)`` to the best-fit hardware (e.g., ``mgnify`` to local/subhak,
    full 217/217 ``pgym_wt`` and ``gamut`` to fir/local, and ``213->217`` backfills to
    32+ GiB GPUs first).
    """
    active = state.get("active", {})
    failures = state.get("failures", {})
    target = target_info["target"]

    eligible: list[EvalTask] = []
    for task in tasks:
        if task.key in active:
            continue
        if failures.get(task.key, 0) >= max_retries:
            continue
        st, _ = local_benchmark_status(msr_root, task.family, task.seed, task.benchmark)
        if st == "done":
            continue
        if target_supports_task(target_info, task, msr_root):
            eligible.append(task)

    if not eligible:
        return None

    # Local/fir (32-40 GiB) immediately finish any 213->217 pgym_wt backfill first
    if target in ("local", "fir"):
        for task in eligible:
            if needs_high_vram_backfill(msr_root, task):
                return task

    # Strict family priority: restrict to the earliest (tier, family) among eligible tasks
    fam_order: dict[str, int] = {}
    for t in tasks:
        if t.family not in fam_order:
            fam_order[t.family] = len(fam_order)

    best_group = min((t.tier, fam_order[t.family]) for t in eligible)
    group_tasks = [t for t in eligible if (t.tier, fam_order[t.family]) == best_group]

    # Hardware-affinity preference within the winning (tier, family)
    pref = {
        "local": ("mgnify", "pgym_wt", "gamut", "rocklin", "pgym_comb"),
        "subhak": ("mgnify", "gamut", "rocklin", "pgym_wt", "pgym_comb"),
        "fir": ("pgym_wt", "gamut", "rocklin", "pgym_comb", "mgnify"),
    }.get(target, ALL_BENCHMARKS)
    rank = {b: i for i, b in enumerate(pref)}
    group_tasks.sort(key=lambda t: (rank.get(t.benchmark, 99), t.seed))
    return group_tasks[0]


def tick_once(
    msr_root: Path,
    families: list[str],
    tiers: tuple[int, ...],
    targets: tuple[str, ...],
    max_slots: dict[str, int],
    dry_run: bool = False,
    state_path: Path = STATE_FILE,
) -> dict[str, Any]:
    state = load_state(state_path)
    tasks = build_task_queue(families=families, tiers=tiers)
    tasks_by_key = {t.key: t for t in tasks}

    # 1. Harvest finished jobs first
    harvest_all(msr_root, state, tasks_by_key)
    if not dry_run:
        atomic_write_json(state_path, state)

    # 2. Probe live GPU capacity across enabled targets
    probes: dict[str, dict[str, Any]] = {}
    if "local" in targets:
        probes["local"] = probe_local_capacity(
            max_slots=max_slots.get("local", 1),
            max_light_slots=max_slots.get("local_light", 2),
        )
    if "subhak" in targets:
        probes["subhak"] = probe_subhak_capacity(max_slots=max_slots.get("subhak", 4))
    if "fir" in targets:
        probes["fir"] = probe_fir_capacity(max_slots=max_slots.get("fir", 6))

    print(f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] CAPACITY PROBE ===", flush=True)
    for t in targets:
        p = probes[t]
        print(f"  {t:8s} free={p['free_slots']}  ({p['reason']})", flush=True)

    # 3. Dispatch highest-priority tasks across free slots
    # Ordering of targets when multiple are free:
    #   - fir (MIG H100s) takes gamut/pgym_wt/rocklin/pgym_comb
    #   - subhak (4x A4500) takes mgnify/gamut/pgym_wt/rocklin/pgym_comb
    #   - local (RTX 5090 32GB) takes any remaining highest-priority task (incl. pgym_wt 213->217 backfills & mgnify!)
    dispatched = []
    target_order = [t for t in ("local", "subhak", "fir") if t in probes]

    # Round-robin across targets with free slots while preserving strict global priority order (7->1)
    while True:
        progress = False
        for t in target_order:
            p = probes[t]
            if p["free_slots"] <= 0:
                continue
            task = pick_next_task_for_target(tasks, msr_root, state, p)
            if task is None:
                continue
            print(f"[DISPATCH] {task.key} -> {t} (dry_run={dry_run})", flush=True)
            try:
                if t == "local":
                    claim = dispatch_local(msr_root, task, dry_run=dry_run)
                elif t == "subhak":
                    claim = dispatch_subhak(msr_root, task, dry_run=dry_run)
                elif t == "fir":
                    claim = dispatch_fir(msr_root, task, dry_run=dry_run)
                else:
                    continue
            except Exception as e:
                print(f"[DISPATCH-ERR] {task.key} on {t}: {e}", flush=True)
                p["free_slots"] = 0
                continue
            state.setdefault("active", {})[task.key] = claim
            if t == "local":
                if task.benchmark in LOCAL_LIGHT_BENCHMARKS:
                    p["free_slots"] -= 1
                    p["allowed_benchmarks"] = set(LOCAL_LIGHT_BENCHMARKS)
                else:
                    # Heavy local benchmark takes exclusive control of the RTX 5090
                    p["free_slots"] = 0
            else:
                p["free_slots"] -= 1
            dispatched.append((task.key, t, claim["job_id"]))
            progress = True
            if not dry_run:
                atomic_write_json(state_path, state)
        if not progress:
            break

    return {"probes": probes, "dispatched": dispatched, "active_count": len(state.get("active", {}))}


def print_status(msr_root: Path, families: list[str], tiers: tuple[int, ...], state_path: Path = STATE_FILE) -> None:
    state = load_state(state_path)
    active = state.get("active", {})
    benches = list(TIER1_BENCHMARKS) + (list(TIER2_BENCHMARKS) if 2 in tiers else [])

    hdr = f"{'PRI':<4s} {'FAMILY':<22s} " + " ".join(f"{b.upper():<14s}" for b in benches)
    print(hdr)
    print("-" * len(hdr))
    total_done = 0
    total_all = 0
    for pri, fam in enumerate(families, 1):
        cells = []
        for b in benches:
            dones, runn = 0, 0
            for s in SEEDS:
                total_all += 1
                st, _ = local_benchmark_status(msr_root, fam, s, b)
                if st == "done":
                    dones += 1
                    total_done += 1
                elif f"{fam}__s{s}__{b}" in active:
                    runn += 1
            cell = f"{dones}/3" + (f" (+{runn}R)" if runn else "")
            cells.append(f"{cell:<14s}")
        print(f"#{pri:<3d} {fam:<22s} " + " ".join(cells))
    print(f"\nOverall: {total_done}/{total_all} tasks DONE, {len(active)} active")
    if active:
        print("\nActive claims:")
        for k, c in sorted(active.items()):
            print(f"  {k:<40s} target={c['target']:<7s} job={c['job_id']:<10s} since={c.get('submitted_at','')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-cluster priority-ordered evaluator for ESM-MSR ablations.")
    ap.add_argument("cmd", choices=["status", "tick", "daemon", "harvest"])
    ap.add_argument("--families", type=str, default=",".join(DEFAULT_FAMILIES))
    ap.add_argument("--tiers", type=str, default="1,2", help="Comma-separated tiers (1=core+mgnify, 2=pgym_comb)")
    ap.add_argument("--targets", type=str, default="local,subhak,fir")
    ap.add_argument("--local_slots", type=int, default=1)
    ap.add_argument("--local_light_slots", type=int, default=2, help="Max stacked local mgnify/rocklin runs on RTX 5090")
    ap.add_argument("--subhak_slots", type=int, default=4)
    ap.add_argument("--fir_slots", type=int, default=6)
    ap.add_argument("--interval", type=int, default=300, help="Daemon poll interval seconds")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    targets = tuple(x.strip() for x in args.targets.split(",") if x.strip())
    max_slots = {
        "local": args.local_slots,
        "local_light": args.local_light_slots,
        "subhak": args.subhak_slots,
        "fir": args.fir_slots,
    }

    if args.cmd == "status":
        print_status(MSR_ROOT, families, tiers)
    elif args.cmd == "harvest":
        state = load_state()
        tasks_by_key = {t.key: t for t in build_task_queue(families=families, tiers=tiers)}
        n = harvest_all(MSR_ROOT, state, tasks_by_key)
        atomic_write_json(STATE_FILE, state)
        print(f"Harvested {n} completed/failed claim(s).")
        print_status(MSR_ROOT, families, tiers)
    elif args.cmd == "tick":
        tick_once(MSR_ROOT, families, tiers, targets, max_slots, dry_run=args.dry_run)
        print_status(MSR_ROOT, families, tiers)
    elif args.cmd == "daemon":
        print(f"=== Starting distributed_eval daemon (interval={args.interval}s, targets={targets}, tiers={tiers}) ===", flush=True)
        while True:
            tick_once(MSR_ROOT, families, tiers, targets, max_slots, dry_run=args.dry_run)
            print_status(MSR_ROOT, families, tiers)
            tasks = build_task_queue(families=families, tiers=tiers)
            remaining = [t for t in tasks if local_benchmark_status(MSR_ROOT, t.family, t.seed, t.benchmark)[0] != "done"]
            state = load_state()
            if not remaining and not state.get("active"):
                print("=== ALL DISTRIBUTED EVAL TASKS COMPLETE! Exiting daemon. ===", flush=True)
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
