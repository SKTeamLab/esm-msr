"""Unit tests for analysis/scoring/distributed_eval.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scoring"))

import distributed_eval as de  # noqa: E402


def _touch(p: Path, size: int = 2048) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)


def test_priority_order_is_7_to_1():
    assert de.DEFAULT_FAMILIES == [
        "FINAL_p0_last4",
        "FINAL_p0_r1a2",
        "FINAL_p0_qkv_outproj",
        "FINAL_p0_seqonly",
        "FINAL_p0_bestabl",
        "FINAL_p0_plddt1",
        "FINAL_p0_plddt_infer",
    ]
    tasks = de.build_task_queue()
    # Tier 1 comes strictly before Tier 2
    t1_idx = [i for i, t in enumerate(tasks) if t.tier == 1]
    t2_idx = [i for i, t in enumerate(tasks) if t.tier == 2]
    assert max(t1_idx) < min(t2_idx)
    # First family in Tier 1 is FINAL_p0_last4, last is FINAL_p0_plddt_infer
    assert tasks[0].family == "FINAL_p0_last4"
    assert tasks[t1_idx[-1]].family == "FINAL_p0_plddt_infer"


def test_completion_detection_and_213_backfill(tmp_path: Path):
    fam = "FINAL_p0_last4"
    # Gamut pending -> partial -> done
    assert de.local_benchmark_status(tmp_path, fam, 1, "gamut")[0] == "pending"
    _touch(tmp_path / "final_bench" / "predictions" / "s2648" / "final_checkpoints" / fam / "s1" / "best.ckpt_sigma1.0_unmasked_predictions.csv")
    assert de.local_benchmark_status(tmp_path, fam, 1, "gamut")[0] == "partial"
    for ds in de.GAMUT_REQUIRED_DATASETS:
        _touch(tmp_path / "final_bench" / "predictions" / ds / "final_checkpoints" / fam / "s1" / "best.ckpt_sigma1.0_unmasked_predictions.csv")
    assert de.local_benchmark_status(tmp_path, fam, 1, "gamut")[0] == "done"

    # PGym WT: 213 assays -> partial AND needs_high_vram_backfill True -> subhak ineligible, local/fir eligible!
    pg_dir = tmp_path / "final_pgym_wt" / fam / "s1"
    for i in range(213):
        _touch(pg_dir / f"ASSAY_{i:03d}.csv")
    assert de.local_benchmark_status(tmp_path, fam, 1, "pgym_wt") == ("partial", "213/217")
    task = de.EvalTask(fam, 1, "pgym_wt", 1, 0)
    assert de.needs_high_vram_backfill(tmp_path, task) is True

    subhak_info = {"target": "subhak", "reachable": True, "free_slots": 4}
    fir_info = {"target": "fir", "reachable": True, "free_slots": 6, "bundles": {"pgym_bundle.tar.ready"}}
    local_info = {"target": "local", "reachable": True, "free_slots": 1}
    assert de.target_supports_task(subhak_info, task, tmp_path) is False
    assert de.target_supports_task(fir_info, task, tmp_path) is True
    assert de.target_supports_task(local_info, task, tmp_path) is True

    # Adding the final 4 -> done
    for i in range(213, 217):
        _touch(pg_dir / f"ASSAY_{i:03d}.csv")
    assert de.local_benchmark_status(tmp_path, fam, 1, "pgym_wt") == ("done", "217/217")


def test_hardware_affinity_preserves_family_priority(tmp_path: Path):
    tasks = de.build_task_queue(families=["FINAL_p0_last4", "FINAL_p0_r1a2"], tiers=(1,))
    state = {"active": {}, "failures": {}}

    subhak_info = {"target": "subhak", "reachable": True, "free_slots": 4}
    fir_info = {"target": "fir", "reachable": True, "free_slots": 6, "bundles": {"pgym_bundle.tar.ready", "domainome_bundle.tar.ready", "rocklin_bundle.tar.ready"}}
    local_info = {"target": "local", "reachable": True, "free_slots": 1}

    # All targets pick highest-priority family FINAL_p0_last4 first, with smart benchmark affinity
    t_sub = de.pick_next_task_for_target(tasks, tmp_path, state, subhak_info)
    t_fir = de.pick_next_task_for_target(tasks, tmp_path, state, fir_info)
    t_loc = de.pick_next_task_for_target(tasks, tmp_path, state, local_info)
    assert t_sub is not None and t_sub.family == "FINAL_p0_last4" and t_sub.benchmark == "mgnify"
    assert t_fir is not None and t_fir.family == "FINAL_p0_last4" and t_fir.benchmark == "pgym_wt"
    assert t_loc is not None and t_loc.family == "FINAL_p0_last4" and t_loc.benchmark == "mgnify"


def test_local_mgnify_stacking_blocks_heavy(tmp_path: Path):
    tasks = de.build_task_queue(families=["FINAL_p0_last4"], tiers=(1,))
    state = {"active": {"FINAL_p0_last4__s1__mgnify": {"target": "local", "job_id": "123"}}, "failures": {}}
    # One local mgnify active -> 1 light slot free, only mgnify/rocklin allowed
    local_info = {
        "target": "local",
        "reachable": True,
        "free_slots": 1,
        "allowed_benchmarks": set(de.LOCAL_LIGHT_BENCHMARKS),
    }
    assert de.target_supports_task(local_info, de.EvalTask("FINAL_p0_last4", 1, "gamut", 1, 0), tmp_path) is False
    assert de.target_supports_task(local_info, de.EvalTask("FINAL_p0_last4", 1, "pgym_wt", 1, 1), tmp_path) is False
    assert de.target_supports_task(local_info, de.EvalTask("FINAL_p0_last4", 1, "rocklin", 1, 2), tmp_path) is True
    assert de.target_supports_task(local_info, de.EvalTask("FINAL_p0_last4", 2, "mgnify", 1, 3), tmp_path) is True
    nxt = de.pick_next_task_for_target(tasks, tmp_path, state, local_info)
    assert nxt is not None and nxt.benchmark == "mgnify" and nxt.seed == 2
