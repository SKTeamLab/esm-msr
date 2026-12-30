#!/usr/bin/env python3
"""GPU inference driver for the resurrected biochemical residue/pair/epistasis case study.

Builds deterministic variant tables and scores them with:
  - 3-seed ESM-MSR (FINAL_p0 s1-s3; sigma=1.0, unmasked Dual-view, plddt_mode='zero')
  - Independent-masked ESM3-small-open true zero-shot (sigma=0.0, independent,
    disable_calibration=True, plddt_mode='one')

Datasets:
  1. `2d1u`: Held-out MegaScale test domain 2D1U (E. coli FecA signaling domain, 72 aa):
       - All 1,368 single mutants
       - All 238,260 contacting doubles (dist <= 8.0 A, |i - j| > 1)
       - Uniform 20-doubles/pair sample across all 2,485 non-adjacent pairs (49,700 doubles,
         flagged `is_dist_sample=True`, covering 2.8-26.8 A without an 8 A density jump)
         plus every non-contacting double-Ala/Ala->Gly mutant (`is_ala_cycle=True`).
  2. `test33_ala`: All 33 held-out domains from `data/splits_oct06_capped.pkl['test']`:
       - All single Ala/Gly mutants (A->G, non-A->A)
       - All non-adjacent (|i - j| > 1) double-Ala/Ala->Gly mutants across all distances
         (43,504 total doubles; 14,107 within <= 8.0 A covering 199/210 WT AA pairs).

Outputs are written atomically outside git tracking (Parquet if pyarrow is installed,
otherwise gzipped CSV `.csv.gz`) and support resume-by-row-count verification.
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "analysis") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "analysis"))
from msr_analysis.paths import resolve_family_dir  # noqa: E402

from esm_msr.config import DEFAULT_BACKBONE, resolve_backbone  # noqa: E402
from esm_msr.inference import (  # noqa: E402
    infer_mutants,
    parse_hparams_to_lora_config,
    plddt_mode_from_hparams,
    resolve_calibration,
)
from esm_msr.models import MSRModel  # noqa: E402

AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")

OUTPUT_COLUMNS = [
    "code",
    "chain",
    "mut_type",
    "wt1",
    "pos1",
    "mut1",
    "wt2",
    "pos2",
    "mut2",
    "dist",
    "seq_dist",
    "is_double",
    "is_ala_cycle",
    "is_dist_sample",
    "wt_lora_pred",
    "mt_lora_pred",
    "combined_pred",
    "combined_pred_additive",
    "combined_dddg_pred",
    "epi_pred",
]


def ala_cycle_target(wt_aa: str) -> str:
    """Return the truncation target for WT interaction scanning (Ala -> Gly, else -> Ala)."""
    return "G" if wt_aa == "A" else "A"


def has_pyarrow() -> bool:
    """Return True if pyarrow is importable in the active Python environment."""
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def output_path_for(out_dir: Path, stem: str, use_parquet: bool) -> Path:
    ext = ".parquet" if use_parquet else ".csv.gz"
    return out_dir / f"{stem}{ext}"


def read_table_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def write_table_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".parquet":
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)


def compute_pdb_seq_and_dists(pdb_path: Path, chain_id: str = "A") -> tuple[str, np.ndarray]:
    """Extract canonical 1-letter sequence and LxL min heavy-atom distance matrix."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = next(struct.get_models())
    if chain_id not in model:
        raise KeyError(f"Chain {chain_id!r} not found in {pdb_path}")
    chain = model[chain_id]
    residues = [r for r in chain.get_residues() if r.id[0] == " "]
    seq_chars: list[str] = []
    coords_list: list[np.ndarray] = []
    for r in residues:
        resname = r.get_resname().strip()
        aa = protein_letters_3to1.get(resname.capitalize(), protein_letters_3to1.get(resname.upper(), "X"))
        if aa not in AA_ORDER:
            raise ValueError(f"Non-canonical residue {resname!r} in {pdb_path}")
        atoms = [a.coord for a in r.get_atoms() if (a.element or "").strip().upper() != "H"]
        if not atoms:
            raise ValueError(f"Residue {r.id} in {pdb_path} has no heavy atoms")
        seq_chars.append(aa)
        coords_list.append(np.asarray(atoms, dtype=np.float32))

    L = len(seq_chars)
    dist_mat = np.zeros((L, L), dtype=np.float32)
    for i in range(L):
        for j in range(i + 1, L):
            d = float(cdist(coords_list[i], coords_list[j]).min())
            dist_mat[i, j] = d
            dist_mat[j, i] = d
    return "".join(seq_chars), dist_mat


def _all_single_combos(wt_aa: str) -> list[str]:
    return [aa for aa in AA_ORDER if aa != wt_aa]


def build_2d1u_table(
    pdb_path: Path,
    chain_id: str = "A",
    seed: int = 42,
    contact_cutoff: float = 8.0,
    n_dist_sample: int = 20,
) -> pd.DataFrame:
    """Build deterministic variant table for 2D1U (all singles, all <=8 A doubles, uniform dist sample)."""
    seq, dist_mat = compute_pdb_seq_and_dists(pdb_path, chain_id)
    L = len(seq)
    code = pdb_path.stem
    rng = np.random.default_rng(seed)

    rows: list[dict] = []
    # 1. All 19 * L single mutants
    for idx0 in range(L):
        pos1 = idx0 + 1
        wt1 = seq[idx0]
        for mt1 in _all_single_combos(wt1):
            rows.append({
                "pdb_file": str(pdb_path),
                "code": code,
                "chain": chain_id,
                "mut_type": f"{wt1}{pos1}{mt1}",
                "mut_type_renumbered": f"{wt1}{pos1}{mt1}",
                "mut_type_pdb": f"{wt1}{pos1}{mt1}",
                "wt1": wt1,
                "pos1": pos1,
                "mut1": mt1,
                "wt2": "",
                "pos2": 0,
                "mut2": "",
                "dist": 0.0,
                "seq_dist": 0,
                "is_double": False,
                "is_ala_cycle": mt1 == ala_cycle_target(wt1),
                "is_dist_sample": False,
            })

    # 2. All non-adjacent pairs |i - j| > 1
    for i in range(L):
        wt1 = seq[i]
        pos1 = i + 1
        mts1 = _all_single_combos(wt1)
        ala1 = ala_cycle_target(wt1)
        for j in range(i + 2, L):
            wt2 = seq[j]
            pos2 = j + 1
            mts2 = _all_single_combos(wt2)
            ala2 = ala_cycle_target(wt2)
            d = float(dist_mat[i, j])
            sdist = pos2 - pos1

            all_pairs = [(m1, m2) for m1 in mts1 for m2 in mts2]
            n_combos = len(all_pairs)
            sample_idx = set(rng.choice(n_combos, size=min(n_dist_sample, n_combos), replace=False).tolist())

            if d <= contact_cutoff:
                chosen_indices = range(n_combos)
            else:
                ala_pair = (ala1, ala2)
                ala_idx = all_pairs.index(ala_pair)
                chosen_set = set(sample_idx)
                chosen_set.add(ala_idx)
                chosen_indices = sorted(chosen_set)

            for k in chosen_indices:
                m1, m2 = all_pairs[k]
                mstr = f"{wt1}{pos1}{m1}:{wt2}{pos2}{m2}"
                rows.append({
                    "pdb_file": str(pdb_path),
                    "code": code,
                    "chain": chain_id,
                    "mut_type": mstr,
                    "mut_type_renumbered": mstr,
                    "mut_type_pdb": mstr,
                    "wt1": wt1,
                    "pos1": pos1,
                    "mut1": m1,
                    "wt2": wt2,
                    "pos2": pos2,
                    "mut2": m2,
                    "dist": d,
                    "seq_dist": sdist,
                    "is_double": True,
                    "is_ala_cycle": (m1 == ala1 and m2 == ala2),
                    "is_dist_sample": (k in sample_idx),
                })

    return pd.DataFrame(rows)


def build_test33_ala_table(
    splits_pkl: Path,
    pdb_dir: Path,
    chain_id: str = "A",
) -> pd.DataFrame:
    """Build single + non-adjacent double-Ala/Ala->Gly scan across all 33 capped test domains."""
    with open(splits_pkl, "rb") as f:
        splits = pickle.load(f)
    test_pdbs = list(splits["test"])
    rows: list[dict] = []

    for pdb_name in test_pdbs:
        pdb_path = pdb_dir / pdb_name
        if not pdb_path.is_file():
            raise FileNotFoundError(f"Missing test PDB: {pdb_path}")
        seq, dist_mat = compute_pdb_seq_and_dists(pdb_path, chain_id)
        L = len(seq)
        code = pdb_path.stem

        # Singles (Ala->Gly, non-Ala->Ala) needed for additive baseline of doubles
        for idx0 in range(L):
            wt1 = seq[idx0]
            pos1 = idx0 + 1
            mt1 = ala_cycle_target(wt1)
            mstr = f"{wt1}{pos1}{mt1}"
            rows.append({
                "pdb_file": str(pdb_path),
                "code": code,
                "chain": chain_id,
                "mut_type": mstr,
                "mut_type_renumbered": mstr,
                "mut_type_pdb": mstr,
                "wt1": wt1,
                "pos1": pos1,
                "mut1": mt1,
                "wt2": "",
                "pos2": 0,
                "mut2": "",
                "dist": 0.0,
                "seq_dist": 0,
                "is_double": False,
                "is_ala_cycle": True,
                "is_dist_sample": False,
            })

        # Non-adjacent double-Ala/Ala->Gly across all distances
        for i in range(L):
            wt1 = seq[i]
            pos1 = i + 1
            mt1 = ala_cycle_target(wt1)
            for j in range(i + 2, L):
                wt2 = seq[j]
                pos2 = j + 1
                mt2 = ala_cycle_target(wt2)
                mstr = f"{wt1}{pos1}{mt1}:{wt2}{pos2}{mt2}"
                rows.append({
                    "pdb_file": str(pdb_path),
                    "code": code,
                    "chain": chain_id,
                    "mut_type": mstr,
                    "mut_type_renumbered": mstr,
                    "mut_type_pdb": mstr,
                    "wt1": wt1,
                    "pos1": pos1,
                    "mut1": mt1,
                    "wt2": wt2,
                    "pos2": pos2,
                    "mut2": mt2,
                    "dist": float(dist_mat[i, j]),
                    "seq_dist": pos2 - pos1,
                    "is_double": True,
                    "is_ala_cycle": True,
                    "is_dist_sample": True,
                })

    return pd.DataFrame(rows)


def load_model_for_spec(
    spec_name: str,
    ckpt_path: Path,
    hparams_path: Path,
    device: torch.device,
    model_dtype: torch.dtype,
) -> tuple[MSRModel, str | None]:
    """Instantiate MSRModel once for either `esm_msr` or `esm3_zs`."""
    if spec_name == "esm_msr":
        sigma = 1.0
        eff_mask_strategy = None
        eff_plddt_mode = None
        eff_disable_cal = False
    elif spec_name == "esm3_zs":
        sigma = 0.0
        eff_mask_strategy = "independent"
        eff_plddt_mode = "one"
        eff_disable_cal = True
    else:
        raise ValueError(f"Unknown spec_name: {spec_name!r}")

    parsed = parse_hparams_to_lora_config(str(hparams_path), sigma=sigma)
    adapter_mode = parsed.get("adapter_mode", "dual")
    lora_mode = parsed.get("lora_mode", "ensemble")
    checkpoint_cal = parsed.get("calibration")
    native_cond_for_mt = bool(parsed.get("native_cond_for_mt", False))
    mask_native_cond_struct = bool(parsed.get("mask_native_cond_struct", False))
    fused_antisymmetric = bool(parsed.get("fused_antisymmetric", False))
    ckpt_plddt_mode = plddt_mode_from_hparams(parsed)
    ckpt_sequence_only = bool(parsed.get("sequence_only", False))
    ckpt_backbone = resolve_backbone(parsed.get("backbone", DEFAULT_BACKBONE))
    ckpt_residual_mt_lora = bool(parsed.get("residual_mt_lora", False))
    lora_config = {
        "wt_config": parsed["wt_config"],
        "mt_config": parsed["mt_config"],
    }
    cal = resolve_calibration(checkpoint_cal, None, None)

    if eff_plddt_mode is None:
        eff_plddt_mode = ckpt_plddt_mode

    logging.info(
        f"Loading {spec_name} ({ckpt_backbone}) from {ckpt_path} on {device} "
        f"(dtype={model_dtype}, sigma={sigma}, mask={eff_mask_strategy}, "
        f"plddt={eff_plddt_mode}, disable_cal={eff_disable_cal})"
    )
    model = MSRModel(
        lora_config=lora_config,
        shared_scale_init=1,
        shared_bias_init=0,
        inference_mode=True,
        log_likelihood=False,
        plddt_mode=eff_plddt_mode,
        sequence_only=ckpt_sequence_only,
        quaternary_mode="single_chain",
        model_dtype=model_dtype,
        adapter_mode=adapter_mode,
        lora_mode=lora_mode,
        tie_mt_scale=cal["tie_mt_scale"],
        per_mutation_bias=cal["per_mutation_bias"],
        native_cond_mt_input=native_cond_for_mt,
        mask_native_cond_struct=mask_native_cond_struct,
        fused_antisymmetric=fused_antisymmetric,
        epistasis_weight=0.5,
        disable_calibration=eff_disable_cal,
        backbone=ckpt_backbone,
        residual_mt_lora=ckpt_residual_mt_lora,
    )
    model.load_lora_weights(checkpoint_path=str(ckpt_path), load_wt_only=False)
    model.to(device)
    model.eval()
    return model, eff_mask_strategy


def score_input_df(
    model: MSRModel,
    mask_strategy: str | None,
    input_df: pd.DataFrame,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    """Score an input DataFrame across 1 or more structures and merge predictions back."""
    scored_chunks: list[pd.DataFrame] = []
    for (pdb_file, code, chain), sub_df in input_df.groupby(["pdb_file", "code", "chain"], sort=False):
        res = infer_mutants(
            model=model,
            df=sub_df.reset_index(drop=True),
            batch_size=batch_size,
            device=device,
            optimize_wt_pass=True,
            quiet=False,
            skip_additive=False,
            skip_reverse=False,
            mask_strategy=mask_strategy,
            calculate_distances=False,
        )
        if len(res) != len(sub_df):
            raise RuntimeError(f"Row mismatch for {code}: input={len(sub_df)}, output={len(res)}")

        # Ensure additive columns exist even on single-only subsets
        for col in [
            "wt_lora_pred",
            "mt_lora_pred",
            "combined_pred",
            "combined_pred_additive",
            "combined_dddg_pred",
            "epi_pred",
        ]:
            if col not in res.columns:
                res[col] = np.nan

        merged = sub_df.reset_index(drop=True).merge(
            res[
                [
                    "code",
                    "chain",
                    "mut_type_renumbered",
                    "wt_lora_pred",
                    "mt_lora_pred",
                    "combined_pred",
                    "combined_pred_additive",
                    "combined_dddg_pred",
                    "epi_pred",
                ]
            ],
            on=["code", "chain", "mut_type_renumbered"],
            how="left",
            validate="one_to_one",
        )
        scored_chunks.append(merged)

    out_df = pd.concat(scored_chunks, ignore_index=True)

    # Validate zero NaNs on predictions
    if out_df["combined_pred"].isna().any():
        raise RuntimeError(f"Found {int(out_df['combined_pred'].isna().sum())} NaNs in combined_pred")
    dbl = out_df[out_df["is_double"]]
    if not dbl.empty and dbl["combined_dddg_pred"].isna().any():
        raise RuntimeError(f"Found {int(dbl['combined_dddg_pred'].isna().sum())} NaNs in double combined_dddg_pred")

    for col in ["dist", "wt_lora_pred", "mt_lora_pred", "combined_pred", "combined_pred_additive", "combined_dddg_pred", "epi_pred"]:
        out_df[col] = out_df[col].astype(np.float32)

    return out_df[OUTPUT_COLUMNS]


def run_job(
    dataset_name: str,
    input_df: pd.DataFrame,
    run_tag: str,
    spec_name: str,
    ckpt_path: Path,
    hparams_path: Path,
    out_dir: Path,
    use_parquet: bool,
    device: torch.device,
    model_dtype: torch.dtype,
    batch_size: int,
    overwrite: bool,
) -> Path:
    stem = f"{dataset_name}_{run_tag}"
    out_path = output_path_for(out_dir, stem, use_parquet)
    alt_path = output_path_for(out_dir, stem, not use_parquet)
    for cand in (out_path, alt_path):
        if not overwrite and cand.is_file():
            existing = read_table_any(cand)
            if len(existing) == len(input_df):
                logging.info(f"[SKIP] {cand} already complete ({len(existing):,} rows).")
                return cand
            logging.warning(f"[RESUME] {cand} has {len(existing)}/{len(input_df)} rows; recomputing.")

    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, mask_strategy = load_model_for_spec(spec_name, ckpt_path, hparams_path, device, model_dtype)
    scored = score_input_df(model, mask_strategy, input_df, batch_size, device)
    write_table_atomic(scored, out_path)

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    rate = len(scored) / max(elapsed, 1e-6)
    dbl = scored[scored["is_double"]]
    dddg_std = float(dbl["combined_dddg_pred"].std()) if not dbl.empty else 0.0
    logging.info(
        f"[DONE] {out_path.name}: rows={len(scored):,} in {elapsed:.1f}s ({rate:.1f} muts/s), "
        f"peak_vram={peak_gb:.2f} GiB, dddg_std={dddg_std:.4f}"
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


def make_smoke_subset(df: pd.DataFrame, max_doubles: int = 180) -> pd.DataFrame:
    """Select a valid self-contained subset (doubles + their constituent singles)."""
    dbl = df[df["is_double"]].head(max_doubles).copy()
    needed_singles = set()
    for _, r in dbl.iterrows():
        needed_singles.add((r["code"], r["chain"], f"{r['wt1']}{r['pos1']}{r['mut1']}"))
        needed_singles.add((r["code"], r["chain"], f"{r['wt2']}{r['pos2']}{r['mut2']}"))
    sng = df[~df["is_double"]]
    sng_keep = sng[
        sng.apply(lambda r: (r["code"], r["chain"], r["mut_type"]) in needed_singles, axis=1)
    ]
    return pd.concat([sng_keep, dbl], ignore_index=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score 2D1U & 33-domain test set for biochemical case study.")
    p.add_argument("--dataset", choices=["2d1u", "test33_ala", "all"], default="all")
    p.add_argument("--models", type=str, default="esm_msr,esm3_zs", help="Comma-separated: esm_msr,esm3_zs")
    p.add_argument("--seeds", type=str, default="1,2,3", help="Comma-separated seeds for esm_msr")
    p.add_argument("--ckpt_root", type=Path, required=True, help="Directory containing FINAL_p0/s{1,2,3}")
    p.add_argument("--pdb_dir", type=Path, required=True, help="Directory containing AlphaFold_model_PDBs")
    p.add_argument("--splits_pkl", type=Path, default=_REPO_ROOT / "data/splits_oct06_capped.pkl")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--model_dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="Run fast ~200-variant smoke check on 2D1U")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    model_dtype = dtype_map[args.model_dtype]
    device = torch.device(args.device)
    use_parquet = has_pyarrow()
    logging.info(f"Storage backend: {'parquet' if use_parquet else 'csv.gz'}")

    models_req = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    datasets: list[tuple[str, pd.DataFrame]] = []
    if args.smoke:
        df_2d1u = build_2d1u_table(args.pdb_dir / "2D1U.pdb")
        smoke_df = make_smoke_subset(df_2d1u, max_doubles=180)
        logging.info(f"Smoke table built: {len(smoke_df)} variants ({smoke_df['is_double'].sum()} doubles)")
        datasets.append(("smoke_2d1u", smoke_df))
        seeds = [seeds[0]]
    else:
        if args.dataset in ("test33_ala", "all"):
            df_t33 = build_test33_ala_table(args.splits_pkl, args.pdb_dir)
            logging.info(
                f"test33_ala table: {len(df_t33):,} rows "
                f"({df_t33['is_double'].sum():,} doubles, "
                f"{(df_t33['is_double'] & (df_t33['dist'] <= 8.0)).sum():,} <=8 A)"
            )
            datasets.append(("test33_ala", df_t33))
        if args.dataset in ("2d1u", "all"):
            df_2d1u = build_2d1u_table(args.pdb_dir / "2D1U.pdb")
            logging.info(
                f"2d1u table: {len(df_2d1u):,} rows "
                f"({(~df_2d1u['is_double']).sum():,} singles, "
                f"{df_2d1u['is_double'].sum():,} doubles, "
                f"{df_2d1u['is_dist_sample'].sum():,} uniform dist-sample)"
            )
            datasets.append(("2d1u", df_2d1u))

    for ds_name, ds_df in datasets:
        if "esm3_zs" in models_req:
            ckpt_dir = resolve_family_dir(args.ckpt_root, "FINAL_p0") / "s1"
            ckpt = ckpt_dir / "best.ckpt"
            hp = ckpt_dir / "hparams.yaml"
            run_job(
                dataset_name=ds_name,
                input_df=ds_df,
                run_tag="esm3_zs",
                spec_name="esm3_zs",
                ckpt_path=ckpt,
                hparams_path=hp,
                out_dir=args.out_dir,
                use_parquet=use_parquet,
                device=device,
                model_dtype=model_dtype,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )

        if "esm_msr" in models_req:
            for s in seeds:
                ckpt_dir = resolve_family_dir(args.ckpt_root, "FINAL_p0") / f"s{s}"
                ckpt = ckpt_dir / "best.ckpt"
                hp = ckpt_dir / "hparams.yaml"
                run_job(
                    dataset_name=ds_name,
                    input_df=ds_df,
                    run_tag=f"esm_msr_s{s}",
                    spec_name="esm_msr",
                    ckpt_path=ckpt,
                    hparams_path=hp,
                    out_dir=args.out_dir,
                    use_parquet=use_parquet,
                    device=device,
                    model_dtype=model_dtype,
                    batch_size=args.batch_size,
                    overwrite=args.overwrite,
                )


if __name__ == "__main__":
    main()
