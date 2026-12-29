#!/usr/bin/env python3
"""Persistent in-memory model cache worker for ChimeraX-ESM-MSR.

Runs inside the user's ESM-MSR inference Python environment as a long-lived
subprocess communicating with ChimeraX over UTF-8 JSON lines on stdin/stdout:

  - Caches the loaded ``MSRModel`` (base ESM3/ESMC backbone + LoRA weights +
    calibration heads) in VRAM or host RAM across repeated screening runs.
  - Supports instant idle offload to CPU RAM (``{"cmd": "offload"}``) so GPU
    VRAM is freed between runs while cutting reload time from disk+init to a
    fast host->device transfer.
  - Maintains small content-hashed (SHA-256) LRU caches for prepared PDBs,
    encoded structure tokens/coordinates, and unmasked WT forward-pass outputs
    so repeated runs on the same structure (e.g. one mutation at a time or
    iterative backbone mutations) skip redundant PDBFixer, structure encoding,
    and WT forward passes.
  - Executes all 4 ChimeraX screening modes in-process (``inference``,
    ``backbone_screen``, ``fast_doubles`` [sharing one model across Stage 1
    and Stage 2], and ``combinatorial_screen``) with zero changes to
    ``src/esm_msr/``.

Never imported by ChimeraX's zero-dependency GUI runtime.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

WORKER_EVENT_PREFIX = "[ESM_MSR_WORKER_EVENT]"

# Bounded LRU capacities to prevent unbounded RAM growth across long sessions
_MAX_PREP_PDB_ENTRIES = 4
_MAX_STRUCT_ENTRIES = 2
_MAX_WT_OUTPUT_ENTRIES = 2


def _safe_print(msg: str) -> None:
    """Print to stdout safely even on non-UTF-8 consoles (e.g. Windows cp1252)."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        safe = (
            msg.replace("\u0394\u0394G", "ddG")
            .replace("\u0394Rank", "dRank")
            .replace("\u03b1", "alpha")
            .replace("\u2192", "->")
            .replace("\u00c5", "A")
            .replace("\u2014", "-")
            .replace("\u2264", "<=")
            .replace("\u2265", ">=")
            .encode(enc, errors="replace")
            .decode(enc, errors="replace")
        )
        print(safe, flush=True)


def emit_worker_event(payload: Dict[str, Any]) -> None:
    """Emit a single-line JSON protocol event parsed by ChimeraX's ``tool.py``."""
    try:
        raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    except Exception:
        raw = json.dumps({"event": "error", "message": "Failed to serialize worker event."})
    # Ensure prefix starts cleanly on its own line (even if tqdm left a partial \r bar)
    sys.stdout.write(f"\n{WORKER_EVENT_PREFIX} {raw}\n")
    sys.stdout.flush()


def _sha256_file(path: str) -> str:
    """Return hex SHA-256 digest of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _file_fingerprint(path: Optional[str]) -> Optional[Tuple[str, int, int]]:
    """Return ``(realpath, mtime_ns, size)`` for an existing file so on-disk edits invalidate cache."""
    if not path:
        return None
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        return (real, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (os.path.abspath(path), -1, -1)


def _norm_opt_float(val: Optional[float]) -> Optional[float]:
    return None if val is None else round(float(val), 6)


def _empty_accelerator_cache() -> None:
    """Release cached allocator memory on CUDA/MPS if torch is imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass
    try:
        mps = getattr(torch_mod, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache"):
            mps.empty_cache()
    except Exception:
        pass


def build_inference_arg_parser() -> argparse.ArgumentParser:
    """Mirror ``src/esm_msr/inference.py`` CLI arguments without importing heavy deps upfront."""
    parser = argparse.ArgumentParser(
        description="In-process inference argument parser for persistent ESM-MSR worker."
    )
    parser.add_argument("--input_csv", type=str, default=None)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--pdb_file", type=str, default=None)
    parser.add_argument("--code", type=str, default="protein")
    parser.add_argument("--chain", type=str, default="A")

    parser.add_argument("--model_missing_regions", action="store_true")
    parser.add_argument("--skip_fix_noncanonical", action="store_true")
    parser.add_argument("--renumber_pdb", action="store_true")

    parser.add_argument("--mode", type=str, choices=["singles", "doubles", "singles+doubles"], default="singles")
    parser.add_argument("--screen_residues", type=str, default=None)
    parser.add_argument("--screen_residues_except", type=str, default=None)
    parser.add_argument("--mutations", type=str, default=None)
    parser.add_argument("--distance_threshold", type=float, default=-1.0)
    parser.add_argument("--calculate_distances", action="store_true")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--backbone_mutation", type=str, default=None)
    parser.add_argument("--no_optimize_wt_pass", action="store_true")
    parser.add_argument("--mask_strategy", type=str, choices=["none", "marginal", "independent"], default=None)
    parser.add_argument("--mask_strategy_wt", type=str, choices=["none", "marginal", "independent"], default=None)
    parser.add_argument("--mask_strategy_mt", type=str, choices=["none", "marginal", "independent"], default=None)
    parser.add_argument("--skip_additive", action="store_true")
    parser.add_argument("--skip_reverse", action="store_true")

    parser.add_argument("--zero_shot", action="store_true")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--load_wt_lora_only", action="store_true")
    parser.add_argument("--lora_config", type=str, default=None)
    parser.add_argument("--hparams_path", type=str, default=None)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--lora_alpha_wt", type=float, default=None)
    parser.add_argument("--lora_alpha_mt", type=float, default=None)
    parser.add_argument("--epistasis_weight", type=float, default=0.5)
    parser.add_argument("--gate_singles_epistasis", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tie_mt_scale", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--per_mutation_bias", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--disable_calibration", action="store_true")
    parser.add_argument("--cal_scale_wt", type=float, default=None)
    parser.add_argument("--cal_bias_wt", type=float, default=None)
    parser.add_argument("--cal_scale_mt", type=float, default=None)
    parser.add_argument("--cal_bias_mt", type=float, default=None)

    parser.add_argument("--backbone", type=str, default=None, choices=["esm3_sm_open_v0", "esmc_600m", "esmc_300m", "esmc_6b"])
    parser.add_argument("--log_likelihood", action="store_true")
    parser.add_argument("--plddt_mode", type=str, default=None, choices=["zero", "one", "infer"])
    parser.add_argument("--use_plddt", action="store_true")
    parser.add_argument("--default_plddt_one", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sequence_only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--quaternary_mode", type=str, default="single_chain")
    parser.add_argument("--model_dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--base_model_loc", type=str, default=None)
    return parser


def build_model_cache_key(
    *,
    eff_backbone: str,
    resolved_ckpt: Optional[str],
    resolved_cfg: Optional[str],
    cfg_inline_hash: Optional[str],
    resolved_base_loc: Optional[str],
    zero_shot: bool,
    device: str,
    model_dtype: str,
    eff_sigma: float,
    lora_alpha_wt: Optional[float],
    lora_alpha_mt: Optional[float],
    eff_plddt_mode: str,
    eff_disable_calibration: bool,
    cal_scale_wt: Optional[float],
    cal_bias_wt: Optional[float],
    cal_scale_mt: Optional[float],
    cal_bias_mt: Optional[float],
    load_wt_lora_only: bool = False,
    epistasis_weight: float = 0.5,
    log_likelihood: bool = False,
    quaternary_mode: str = "single_chain",
    eff_sequence_only: bool = False,
    tie_mt_scale: bool = False,
    per_mutation_bias: bool = True,
) -> Tuple[Any, ...]:
    """Construct a strict hashable cache key covering every weight- and model-defining parameter.

    Note: ``mask_strategy`` is intentionally excluded because masking is applied dynamically
    during forward passes, so switching masking strategy reuses the cached model weights.
    """
    return (
        str(eff_backbone),
        _file_fingerprint(resolved_ckpt),
        _file_fingerprint(resolved_cfg),
        cfg_inline_hash,
        os.path.realpath(resolved_base_loc) if resolved_base_loc else None,
        bool(zero_shot),
        str(device),
        str(model_dtype),
        round(float(eff_sigma), 6),
        _norm_opt_float(lora_alpha_wt),
        _norm_opt_float(lora_alpha_mt),
        str(eff_plddt_mode),
        bool(eff_disable_calibration),
        _norm_opt_float(cal_scale_wt),
        _norm_opt_float(cal_bias_wt),
        _norm_opt_float(cal_scale_mt),
        _norm_opt_float(cal_bias_mt),
        bool(load_wt_lora_only),
        round(float(epistasis_weight), 6),
        bool(log_likelihood),
        str(quaternary_mode),
        bool(eff_sequence_only),
        bool(tie_mt_scale),
        bool(per_mutation_bias),
    )


def _extract_inference_argv_from_cmd(cmd: Sequence[str]) -> List[str]:
    """Extract the CLI argument slice following ``inference.py`` from a subprocess command list."""
    cmd_list = [str(x) for x in cmd]
    for idx, tok in enumerate(cmd_list):
        if os.path.basename(tok).lower() == "inference.py":
            return cmd_list[idx + 1 :]
    raise RuntimeError(f"Could not locate inference.py inside command: {cmd_list}")


def _lru_put(cache: OrderedDict, key: Any, value: Any, max_size: int, on_evict: Optional[Callable[[Any], None]] = None) -> None:
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > max_size:
        _, evicted = cache.popitem(last=False)
        if on_evict is not None:
            try:
                on_evict(evicted)
            except Exception:
                pass


class ModelCacheSession:
    """Holds one cached ``MSRModel`` plus bounded structure / WT-pass / prepared-PDB caches."""

    def __init__(self, repo_dir: str, *, emit_events: bool = True) -> None:
        self.repo_dir = os.path.abspath(os.path.expanduser(repo_dir))
        self.repo_src = os.path.join(self.repo_dir, "src")
        self._plugin_src = os.path.dirname(os.path.abspath(__file__))
        self.emit_events = bool(emit_events)

        for p in (self.repo_src, self._plugin_src):
            if p and p not in sys.path:
                sys.path.insert(0, p)

        self._work_root = tempfile.mkdtemp(prefix="esm_msr_worker_cache_")
        self._prep_counter = 0

        self._model: Any = None
        self._model_key: Optional[Tuple[Any, ...]] = None
        self._meta: Dict[str, Any] = {}
        self._offloaded: bool = False

        # Content-hashed caches (kept on CPU so GPU VRAM stays clean and offload is instant)
        self._hf_ckpt_cache: Dict[str, str] = {}
        self._prep_pdb_cache: OrderedDict = OrderedDict()
        self._struct_cache: OrderedDict = OrderedDict()
        self._wt_output_cache: OrderedDict = OrderedDict()

        # Stats for diagnostics and tests
        self.stats: Dict[str, int] = {
            "model_loads": 0,
            "model_hits": 0,
            "ram_restores": 0,
            "offloads": 0,
            "unloads": 0,
            "struct_hits": 0,
            "wt_pass_hits": 0,
            "prep_pdb_hits": 0,
        }

    def _emit_status(self, state: str, message: str = "") -> None:
        if not self.emit_events:
            return
        payload: Dict[str, Any] = {
            "event": "status",
            "state": state,
            "backbone": self._meta.get("backbone", ""),
            "device": self._meta.get("device", ""),
            "dtype": self._meta.get("dtype", ""),
            "checkpoint": self._meta.get("checkpoint_label", ""),
            "zero_shot": bool(self._meta.get("zero_shot", False)),
            "offloaded": bool(self._offloaded),
            "has_wt_cache": len(self._wt_output_cache) > 0,
            "message": message,
        }
        emit_worker_event(payload)

    def _drop_model_only(self) -> None:
        if self._model is not None:
            try:
                self._model = None
            finally:
                self._model_key = None
                self._meta = {}
                self._offloaded = False
                self._struct_cache.clear()
                self._wt_output_cache.clear()
                gc.collect()
                _empty_accelerator_cache()

    def offload_to_cpu(self) -> bool:
        """Move cached model from GPU/MPS to host CPU RAM to free VRAM while keeping fast reload."""
        if self._model is None:
            self._emit_status("empty", "No model currently loaded.")
            return False
        dev_type = str(self._meta.get("device_type", "cpu"))
        if dev_type == "cpu":
            self._emit_status("loaded_device", "Model already resident in CPU RAM.")
            return False
        if self._offloaded:
            self._emit_status("offloaded_cpu", "Model already offloaded to CPU RAM.")
            return False

        t0 = time.perf_counter()
        try:
            self._model.to("cpu")
        except Exception as exc:
            # Never leave a half-moved split-device zombie model behind if CPU transfer fails
            self._drop_model_only()
            self._emit_status("empty", f"Offload failed ({type(exc).__name__}); model cleared.")
            raise
        self._offloaded = True
        gc.collect()
        _empty_accelerator_cache()
        self.stats["offloads"] += 1
        dt = time.perf_counter() - t0
        _safe_print(
            f"[Cache] Offloaded {self._meta.get('backbone', 'model')} to CPU RAM in {dt:.2f}s (VRAM freed)."
        )
        self._emit_status("offloaded_cpu", f"Offloaded to CPU RAM ({dt:.2f}s); VRAM freed.")
        return True

    def unload(self, *, reason: str = "") -> bool:
        """Unload cached model and clear all structure / WT-pass / prepared-PDB caches."""
        had_anything = (
            self._model is not None
            or bool(self._struct_cache)
            or bool(self._wt_output_cache)
            or bool(self._prep_pdb_cache)
        )
        self._drop_model_only()
        self._struct_cache.clear()
        self._wt_output_cache.clear()
        for entry in list(self._prep_pdb_cache.values()):
            d = entry.get("dir") if isinstance(entry, dict) else None
            if d and os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        self._prep_pdb_cache.clear()
        gc.collect()
        _empty_accelerator_cache()
        if had_anything:
            self.stats["unloads"] += 1
            note = f" ({reason})" if reason else ""
            _safe_print(f"[Cache] Unloaded cached model and cleared RAM/VRAM{note}.")
        self._emit_status("empty", reason or "Unloaded.")
        return had_anything

    def close(self) -> None:
        """Release all memory and temporary directories owned by this worker session."""
        try:
            self.unload(reason="worker shutdown")
        finally:
            if self._work_root and os.path.isdir(self._work_root):
                shutil.rmtree(self._work_root, ignore_errors=True)

    def _resolve_hf_checkpoint(self, ckpt_spec: str) -> str:
        cached = self._hf_ckpt_cache.get(ckpt_spec)
        if cached and os.path.isfile(cached):
            return cached
        from esm_msr.downloads import resolve_checkpoint_spec

        resolved = resolve_checkpoint_spec(ckpt_spec)
        self._hf_ckpt_cache[ckpt_spec] = resolved
        return resolved

    def resolve_and_get_model(self, args: argparse.Namespace) -> Tuple[Any, Dict[str, Any], bool]:
        """Resolve model configuration from ``args`` and return ``(model, info_dict, cache_hit)``."""
        import torch
        from esm_msr.config import DEFAULT_BACKBONE, is_esmc_backbone, resolve_backbone
        from esm_msr.inference import (
            apply_lora_alpha_overrides,
            build_zeroshot_lora_config,
            calibration_from_hparams,
            configure_base_model_location,
            parse_hparams_to_lora_config,
            plddt_mode_from_hparams,
            resolve_calibration,
            resolve_effective_mask_strategy,
            resolve_plddt_mode,
            warn_sigma_zero_settings,
        )
        from esm_msr.models import MSRModel

        zero_shot = bool(getattr(args, "zero_shot", False))
        raw_ckpt = getattr(args, "checkpoint_path", None)
        if zero_shot and raw_ckpt is not None:
            raise AssertionError(
                "--zero_shot cannot be combined with --checkpoint_path. "
                "Omit --zero_shot and pass --sigma 0.0 to run a checkpoint zero-LoRA control."
            )

        cal_scale_wt = getattr(args, "cal_scale_wt", None)
        cal_bias_wt = getattr(args, "cal_bias_wt", None)
        cal_scale_mt = getattr(args, "cal_scale_mt", None)
        cal_bias_mt = getattr(args, "cal_bias_mt", None)
        lora_alpha_wt = getattr(args, "lora_alpha_wt", None)
        lora_alpha_mt = getattr(args, "lora_alpha_mt", None)

        has_manual_cal = any(v is not None for v in (cal_scale_wt, cal_bias_wt, cal_scale_mt, cal_bias_mt))
        if zero_shot:
            if has_manual_cal:
                raise AssertionError("--zero_shot disables calibration heads and cannot be combined with --cal_* overrides.")
            if (lora_alpha_wt is not None and float(lora_alpha_wt) != 0.0) or (
                lora_alpha_mt is not None and float(lora_alpha_mt) != 0.0
            ):
                raise AssertionError("--zero_shot requires zero LoRA alpha (omit --lora_alpha_wt/--lora_alpha_mt or set to 0).")

        ckpt_path: Optional[str] = None
        if raw_ckpt:
            if str(raw_ckpt).strip().lower().startswith("hf://"):
                ckpt_path = self._resolve_hf_checkpoint(str(raw_ckpt).strip())
            else:
                ckpt_path = os.path.abspath(os.path.expanduser(str(raw_ckpt)))

        eff_sigma = 0.0 if zero_shot else float(getattr(args, "sigma", 1.0))
        lora_config_arg = getattr(args, "lora_config", None)
        hparams_arg = getattr(args, "hparams_path", None)

        lora_config = None
        resolved_cfg_file: Optional[str] = None
        cfg_inline_hash: Optional[str] = None
        adapter_mode = "dual"
        lora_mode = "ensemble"
        checkpoint_cal = None
        ckpt_mask_strategy = None
        native_cond_for_mt = False
        mask_native_cond_struct = False
        fused_antisymmetric = False
        ckpt_plddt_mode = "one" if zero_shot else "zero"
        ckpt_sequence_only = False
        ckpt_disable_calibration = bool(zero_shot)
        ckpt_backbone = DEFAULT_BACKBONE
        ckpt_residual_mt_lora = False
        ckpt_mlp_head = False
        ckpt_mlp_hidden_dim = 512
        ckpt_mlp_raw_output = False
        ckpt_mlp_antisym_diff = False
        ckpt_freeze_backbone = False

        if lora_config_arg:
            expanded = os.path.abspath(os.path.expanduser(str(lora_config_arg)))
            if os.path.isfile(expanded):
                resolved_cfg_file = expanded
                with open(expanded, "r", encoding="utf-8") as fh:
                    lora_config = json.load(fh)
            else:
                cfg_inline_hash = hashlib.sha256(str(lora_config_arg).encode("utf-8")).hexdigest()
                lora_config = json.loads(str(lora_config_arg))

            adapter_mode = lora_config.get("adapter_mode", "dual")
            lora_mode = lora_config.get("lora_mode", "ensemble")
            checkpoint_cal = calibration_from_hparams(lora_config)
            ckpt_mask_strategy = lora_config.get("mask_strategy")
            native_cond_for_mt = bool(lora_config.get("native_cond_for_mt", False))
            mask_native_cond_struct = bool(lora_config.get("mask_native_cond_struct", False))
            fused_antisymmetric = bool(lora_config.get("fused_antisymmetric", False))
            ckpt_plddt_mode = "one" if zero_shot else plddt_mode_from_hparams(lora_config)
            ckpt_sequence_only = bool(lora_config.get("sequence_only", False))
            ckpt_disable_calibration = bool(zero_shot) or bool(lora_config.get("disable_calibration", False))
            ckpt_backbone = resolve_backbone(lora_config.get("backbone", DEFAULT_BACKBONE))
            ckpt_residual_mt_lora = bool(lora_config.get("residual_mt_lora", False))
            ckpt_mlp_head = bool(lora_config.get("mlp_head", False))
            ckpt_mlp_hidden_dim = int(lora_config.get("mlp_hidden_dim", 512))
            ckpt_mlp_raw_output = bool(lora_config.get("mlp_raw_output", False))
            ckpt_mlp_antisym_diff = bool(lora_config.get("mlp_antisym_diff", False))
            ckpt_freeze_backbone = bool(lora_config.get("freeze_backbone", False))
            apply_lora_alpha_overrides(
                lora_config["wt_config"],
                lora_config["mt_config"],
                sigma=eff_sigma,
                lora_alpha_wt=0.0 if zero_shot else lora_alpha_wt,
                lora_alpha_mt=0.0 if zero_shot else lora_alpha_mt,
            )
        else:
            hp_path = os.path.abspath(os.path.expanduser(str(hparams_arg))) if hparams_arg else None
            if not hp_path and ckpt_path:
                sib = os.path.join(os.path.dirname(ckpt_path), "hparams.yaml")
                if os.path.isfile(sib):
                    hp_path = sib
            if hp_path:
                resolved_cfg_file = hp_path
                parsed_cfg = parse_hparams_to_lora_config(
                    hp_path,
                    sigma=eff_sigma,
                    lora_alpha_wt=0.0 if zero_shot else lora_alpha_wt,
                    lora_alpha_mt=0.0 if zero_shot else lora_alpha_mt,
                )
                adapter_mode = parsed_cfg.get("adapter_mode", "dual")
                lora_mode = parsed_cfg.get("lora_mode", "ensemble")
                checkpoint_cal = parsed_cfg.get("calibration")
                ckpt_mask_strategy = parsed_cfg.get("mask_strategy")
                native_cond_for_mt = bool(parsed_cfg.get("native_cond_for_mt", False))
                mask_native_cond_struct = bool(parsed_cfg.get("mask_native_cond_struct", False))
                fused_antisymmetric = bool(parsed_cfg.get("fused_antisymmetric", False))
                ckpt_plddt_mode = "one" if zero_shot else plddt_mode_from_hparams(parsed_cfg)
                ckpt_sequence_only = bool(parsed_cfg.get("sequence_only", False))
                ckpt_disable_calibration = bool(zero_shot) or bool(parsed_cfg.get("disable_calibration", False))
                ckpt_backbone = resolve_backbone(parsed_cfg.get("backbone", DEFAULT_BACKBONE))
                ckpt_residual_mt_lora = bool(parsed_cfg.get("residual_mt_lora", False))
                ckpt_mlp_head = bool(parsed_cfg.get("mlp_head", False))
                ckpt_mlp_hidden_dim = int(parsed_cfg.get("mlp_hidden_dim", 512))
                ckpt_mlp_raw_output = bool(parsed_cfg.get("mlp_raw_output", False))
                ckpt_mlp_antisym_diff = bool(parsed_cfg.get("mlp_antisym_diff", False))
                ckpt_freeze_backbone = bool(parsed_cfg.get("freeze_backbone", False))
                lora_config = {"wt_config": parsed_cfg["wt_config"], "mt_config": parsed_cfg["mt_config"]}
            elif not ckpt_path and (
                zero_shot
                or eff_sigma == 0.0
                or (
                    lora_alpha_wt is not None and float(lora_alpha_wt) == 0.0
                    and lora_alpha_mt is not None and float(lora_alpha_mt) == 0.0
                )
            ):
                lora_config = build_zeroshot_lora_config()
            else:
                raise AssertionError(
                    "Either --lora_config, --hparams_path, --checkpoint_path (with sibling hparams.yaml), "
                    "or --zero_shot must be provided."
                )

        plddt_arg = getattr(args, "plddt_mode", None)
        use_plddt_arg = bool(getattr(args, "use_plddt", False))
        def_plddt_one = getattr(args, "default_plddt_one", None)
        if plddt_arg is not None:
            eff_plddt_mode = resolve_plddt_mode(plddt_mode=plddt_arg)
        elif use_plddt_arg:
            eff_plddt_mode = "infer"
        elif def_plddt_one is not None:
            eff_plddt_mode = "one" if def_plddt_one else "zero"
        else:
            eff_plddt_mode = ckpt_plddt_mode

        backbone_arg = getattr(args, "backbone", None)
        eff_backbone = resolve_backbone(backbone_arg if backbone_arg is not None else ckpt_backbone)
        if ckpt_path is not None and backbone_arg is not None and eff_backbone != ckpt_backbone:
            raise AssertionError(
                f"Requested --backbone '{eff_backbone}' does not match checkpoint hparams backbone '{ckpt_backbone}'."
            )

        seq_only_arg = getattr(args, "sequence_only", None)
        eff_sequence_only = (ckpt_sequence_only if seq_only_arg is None else bool(seq_only_arg)) or is_esmc_backbone(eff_backbone)
        eff_disable_calibration = bool(getattr(args, "disable_calibration", False)) or ckpt_disable_calibration
        if eff_disable_calibration and has_manual_cal:
            raise AssertionError(
                "Manual calibration overrides (--cal_scale_wt/--cal_bias_wt/--cal_scale_mt/--cal_bias_mt) "
                "cannot be combined with --disable_calibration."
            )

        eff_mask_strategy = resolve_effective_mask_strategy(
            ckpt_mask_strategy,
            mask_strategy=getattr(args, "mask_strategy", None),
            mask_strategy_wt=getattr(args, "mask_strategy_wt", None),
            mask_strategy_mt=getattr(args, "mask_strategy_mt", None),
            zero_shot=zero_shot,
        )

        dtype_str = str(getattr(args, "model_dtype", "float32"))
        dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
        model_dtype = dtype_map[dtype_str]
        device = torch.device(str(getattr(args, "device", "cpu")))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise AssertionError(
                f"Requested --device '{device}', but CUDA is not available in this Python environment. "
                "Switch Compute Device to 'cpu' (or 'mps' on Apple Silicon), or install a CUDA-enabled PyTorch build."
            )
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise AssertionError("Requested --device 'mps', but Apple Metal (MPS) is not available.")
        if device.type == "cpu" and (
            model_dtype == torch.float16
            or (model_dtype == torch.bfloat16 and not is_esmc_backbone(eff_backbone))
        ):
            raise AssertionError(
                f"--model_dtype '{dtype_str}' is not supported for {eff_backbone} on CPU. "
                "Use --model_dtype float32 when running on CPU."
            )

        cal = resolve_calibration(
            checkpoint_cal,
            getattr(args, "tie_mt_scale", None),
            getattr(args, "per_mutation_bias", None),
        )
        eff_alpha_wt = lora_config["wt_config"].get("lora_alpha") if isinstance(lora_config.get("wt_config"), dict) else None
        eff_alpha_mt = lora_config["mt_config"].get("lora_alpha") if isinstance(lora_config.get("mt_config"), dict) else None
        warn_sigma_zero_settings(
            sigma=eff_sigma,
            disable_calibration=eff_disable_calibration,
            plddt_mode=eff_plddt_mode,
            has_checkpoint=(ckpt_path is not None),
            sequence_only=eff_sequence_only,
            backbone=eff_backbone,
            lora_alpha_wt=eff_alpha_wt,
            lora_alpha_mt=eff_alpha_mt,
            mask_strategy=eff_mask_strategy,
        )

        raw_base_loc = getattr(args, "base_model_loc", None)
        resolved_base_loc = os.path.abspath(os.path.expanduser(str(raw_base_loc))) if raw_base_loc else None
        load_wt_only = bool(getattr(args, "load_wt_lora_only", False))
        epistasis_weight = float(getattr(args, "epistasis_weight", 0.5))
        log_likelihood = bool(getattr(args, "log_likelihood", False))
        quaternary_mode = str(getattr(args, "quaternary_mode", "single_chain"))

        model_key = build_model_cache_key(
            eff_backbone=eff_backbone,
            resolved_ckpt=ckpt_path,
            resolved_cfg=resolved_cfg_file,
            cfg_inline_hash=cfg_inline_hash,
            resolved_base_loc=resolved_base_loc,
            zero_shot=zero_shot,
            device=str(device),
            model_dtype=dtype_str,
            eff_sigma=eff_sigma,
            lora_alpha_wt=lora_alpha_wt,
            lora_alpha_mt=lora_alpha_mt,
            eff_plddt_mode=eff_plddt_mode,
            eff_disable_calibration=eff_disable_calibration,
            cal_scale_wt=cal_scale_wt,
            cal_bias_wt=cal_bias_wt,
            cal_scale_mt=cal_scale_mt,
            cal_bias_mt=cal_bias_mt,
            load_wt_lora_only=load_wt_only,
            epistasis_weight=epistasis_weight,
            log_likelihood=log_likelihood,
            quaternary_mode=quaternary_mode,
            eff_sequence_only=eff_sequence_only,
            tie_mt_scale=cal["tie_mt_scale"],
            per_mutation_bias=cal["per_mutation_bias"],
        )

        info: Dict[str, Any] = {
            "model_key": model_key,
            "device": device,
            "eff_backbone": eff_backbone,
            "eff_mask_strategy": eff_mask_strategy,
            "eff_plddt_mode": eff_plddt_mode,
            "eff_disable_calibration": eff_disable_calibration,
            "dtype_str": dtype_str,
        }

        if self._model is not None and self._model_key == model_key:
            self.stats["model_hits"] += 1
            if self._offloaded:
                t_res = time.perf_counter()
                try:
                    self._model.to(device)
                except Exception as exc:
                    # Clean up immediately so a CUDA OOM during RAM->GPU restore never leaves
                    # a half-moved split-device model stranding VRAM.
                    self._drop_model_only()
                    self._emit_status("empty", f"Restore to {device} failed ({type(exc).__name__}); cache cleared.")
                    raise
                self._offloaded = False
                self.stats["ram_restores"] += 1
                dt = time.perf_counter() - t_res
                _safe_print(f"[Cache] Restored {eff_backbone} from CPU RAM to {device} in {dt:.2f}s.")
                self._emit_status("loaded_device", f"Restored to {device} ({dt:.2f}s).")
            else:
                _safe_print(f"[Cache] Reusing cached {eff_backbone} on {device} (skipped model load).")
                self._emit_status("loaded_device", f"Reusing cached {eff_backbone} on {device}.")
            return self._model, info, True

        # Cache miss or configuration change -> drop previous model before loading new one
        if self._model is not None:
            _safe_print(
                f"[Cache] Model configuration changed; replacing cached {self._meta.get('backbone', 'model')} "
                f"with {eff_backbone} ({dtype_str} on {device})..."
            )
            self._drop_model_only()

        ckpt_label = "zero-shot" if zero_shot else (os.path.basename(ckpt_path) if ckpt_path else "no-ckpt")
        self._meta = {
            "backbone": eff_backbone,
            "device": str(device),
            "device_type": device.type,
            "dtype": dtype_str,
            "checkpoint_label": ckpt_label,
            "zero_shot": zero_shot,
        }
        self._emit_status("loading", f"Loading {eff_backbone} ({dtype_str}) on {device}...")
        _safe_print(
            f"[Cache] Loading {eff_backbone} into persistent worker on {device} "
            f"(dtype={dtype_str}, ckpt={ckpt_label}, alpha_wt={eff_alpha_wt}, alpha_mt={eff_alpha_mt})..."
        )

        t_load = time.perf_counter()
        prev_infra = os.environ.get("INFRA_PROVIDER")
        prev_esmc6b = os.environ.get("ESMC6B_DIR")
        saved_cwd = None
        model = None
        try:
            saved_cwd = configure_base_model_location(resolved_base_loc, backbone=eff_backbone)
            try:
                model = MSRModel(
                    lora_config=lora_config,
                    shared_scale_init=1,
                    shared_bias_init=0,
                    inference_mode=True,
                    log_likelihood=log_likelihood,
                    plddt_mode=eff_plddt_mode,
                    sequence_only=eff_sequence_only,
                    quaternary_mode=quaternary_mode,
                    model_dtype=model_dtype,
                    adapter_mode=adapter_mode,
                    lora_mode=lora_mode,
                    tie_mt_scale=cal["tie_mt_scale"],
                    per_mutation_bias=cal["per_mutation_bias"],
                    native_cond_mt_input=native_cond_for_mt,
                    mask_native_cond_struct=mask_native_cond_struct,
                    fused_antisymmetric=fused_antisymmetric,
                    epistasis_weight=epistasis_weight,
                    disable_calibration=eff_disable_calibration,
                    backbone=eff_backbone,
                    mlp_head=ckpt_mlp_head,
                    mlp_hidden_dim=ckpt_mlp_hidden_dim,
                    mlp_raw_output=ckpt_mlp_raw_output,
                    mlp_antisym_diff=ckpt_mlp_antisym_diff,
                    freeze_backbone=ckpt_freeze_backbone,
                    residual_mt_lora=ckpt_residual_mt_lora,
                )
            finally:
                if saved_cwd is not None:
                    os.chdir(saved_cwd)
                if prev_infra is None:
                    os.environ.pop("INFRA_PROVIDER", None)
                else:
                    os.environ["INFRA_PROVIDER"] = prev_infra
                if prev_esmc6b is None:
                    os.environ.pop("ESMC6B_DIR", None)
                else:
                    os.environ["ESMC6B_DIR"] = prev_esmc6b

            if ckpt_path is not None:
                model.load_lora_weights(checkpoint_path=ckpt_path, load_wt_only=load_wt_only)

            model.apply_calibration_overrides(
                scale_wt=cal_scale_wt,
                bias_wt=cal_bias_wt,
                scale_mt=cal_scale_mt,
                bias_mt=cal_bias_mt,
            )
            model.to(device)
            model.eval()
        except Exception as exc:
            model = None
            self._model = None
            self._model_key = None
            self._meta = {}
            self._offloaded = False
            gc.collect()
            _empty_accelerator_cache()
            self._emit_status("empty", f"Load failed: {type(exc).__name__}")
            raise

        self._model = model
        self._model_key = model_key
        self._offloaded = False
        self.stats["model_loads"] += 1
        dt = time.perf_counter() - t_load
        _safe_print(f"[Cache] Loaded {eff_backbone} on {device} in {dt:.1f}s (now cached in memory).")
        self._emit_status("loaded_device", f"Loaded in {dt:.1f}s.")
        return model, info, False

    def get_or_prepare_pdb(
        self,
        src_pdb: str,
        chain: str,
        *,
        skip_fix_noncanonical: bool,
        model_missing_regions: bool = False,
        renumber_pdb: bool = False,
    ) -> Tuple[str, str]:
        """Cache PDB/mmCIF conversion & PDBFixer repair by input file SHA-256 content hash."""
        from esm_msr.preprocess import (
            convert_mmcif_to_pdb,
            fix_noncanonical_residues,
            is_mmcif_path,
            repair_pdb,
            renumber_pdb as do_renumber_pdb,
        )

        do_prep = (not skip_fix_noncanonical) or model_missing_regions or renumber_pdb
        was_mmcif = is_mmcif_path(src_pdb)
        if not do_prep and not was_mmcif:
            return src_pdb, str(chain)

        file_hash = _sha256_file(src_pdb)
        key = (file_hash, str(chain), bool(skip_fix_noncanonical), bool(model_missing_regions), bool(renumber_pdb))
        cached = self._prep_pdb_cache.get(key)
        if cached and os.path.isfile(cached["pdb"]):
            self._prep_pdb_cache.move_to_end(key)
            self.stats["prep_pdb_hits"] += 1
            return cached["pdb"], cached["chain"]

        self._prep_counter += 1
        prep_dir = os.path.join(self._work_root, f"prep_{self._prep_counter}")
        os.makedirs(prep_dir, exist_ok=True)
        work_src = os.path.join(prep_dir, os.path.basename(src_pdb))
        shutil.copy2(src_pdb, work_src)
        target_pdb = work_src
        target_chain = str(chain)

        if was_mmcif:
            cif_pdb = os.path.join(prep_dir, "from_cif.pdb")
            logging.info(f"Converting mmCIF input '{src_pdb}' (chain '{target_chain}') to PDB...")
            target_pdb, mapped_chain = convert_mmcif_to_pdb(work_src, cif_pdb, target_chain=target_chain)
            if mapped_chain is not None:
                target_chain = mapped_chain

        if do_prep:
            prep_pdb = target_pdb if was_mmcif else os.path.join(prep_dir, "inference_prep.pdb")
            if not was_mmcif:
                shutil.copy2(target_pdb, prep_pdb)
            if not skip_fix_noncanonical:
                logging.info("Replacing non-canonical residues...")
                fix_noncanonical_residues(prep_pdb, prep_pdb, verbose=False)
            if model_missing_regions:
                logging.info("Repairing missing regions with PDBFixer...")
                if not repair_pdb(prep_pdb, prep_pdb, chain_id=target_chain):
                    raise AssertionError(f"repair_pdb failed for {prep_pdb} chain {target_chain}.")
            if renumber_pdb:
                logging.info("Renumbering PDB residues sequentially...")
                do_renumber_pdb(prep_pdb, prep_pdb)
            target_pdb = prep_pdb

        def _evict(entry: Any) -> None:
            d = entry.get("dir") if isinstance(entry, dict) else None
            if d and os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)

        _lru_put(
            self._prep_pdb_cache,
            key,
            {"pdb": target_pdb, "chain": target_chain, "dir": prep_dir},
            _MAX_PREP_PDB_ENTRIES,
            on_evict=_evict,
        )
        return target_pdb, target_chain

    def _get_preprocessed_structure(
        self,
        real_preprocess_fn: Callable,
        model: Any,
        pdb_path: str,
        chain: Any,
        dev: Any,
        backbone_mutation: Optional[str],
        *,
        assert_wt: bool = False,
        assert_mut: bool = False,
        mask_ctx: bool = False,
        mask_struct_only: bool = False,
        eff_backbone: str = "",
        dtype_str: str = "float32",
    ) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        """Return ``(struct_key, (seq_toks, coords, plddt, struct_toks, wt_seq_str))`` using content-hashed LRU."""
        file_hash = _sha256_file(pdb_path)
        chain_key = tuple(chain) if isinstance(chain, (list, tuple)) else str(chain)
        has_struct_enc = bool(getattr(model, "structure_encoder", None) is not None)
        struct_key = (
            file_hash,
            chain_key,
            str(backbone_mutation or ""),
            bool(assert_wt),
            bool(assert_mut),
            bool(mask_ctx),
            bool(mask_struct_only),
            str(eff_backbone),
            str(dtype_str),
            has_struct_enc,
        )
        cached = self._struct_cache.get(struct_key)
        if cached is not None:
            self._struct_cache.move_to_end(struct_key)
            self.stats["struct_hits"] += 1
            seq_c, coords_c, plddt_c, struct_c, seq_s = cached
            return struct_key, (
                seq_c.to(dev).clone(),
                coords_c.to(dev).clone(),
                plddt_c.to(dev).clone(),
                struct_c.to(dev).clone() if struct_c is not None else None,
                seq_s,
            )

        res = real_preprocess_fn(
            model,
            pdb_path,
            chain,
            dev,
            backbone_mutation,
            assert_wt=assert_wt,
            assert_mut=assert_mut,
            mask_ctx=mask_ctx,
            mask_struct_only=mask_struct_only,
        )
        seq_t, coords_t, plddt_t, struct_t, seq_s = res
        cpu_entry = (
            seq_t.detach().cpu(),
            coords_t.detach().cpu(),
            plddt_t.detach().cpu(),
            struct_t.detach().cpu() if struct_t is not None else None,
            seq_s,
        )
        _lru_put(self._struct_cache, struct_key, cpu_entry, _MAX_STRUCT_ENTRIES)
        return struct_key, res

    def _get_or_compute_wt_output(
        self,
        model_key: Tuple[Any, ...],
        struct_key: Tuple[Any, ...],
        dev: Any,
        compute_fn: Callable[[], Any],
    ) -> Any:
        """Cache the single unmasked WT forward pass output on CPU keyed by ``(model_key, struct_key)``."""
        wt_key = (model_key, struct_key)
        cached = self._wt_output_cache.get(wt_key)
        if cached is not None:
            self._wt_output_cache.move_to_end(wt_key)
            self.stats["wt_pass_hits"] += 1
            _safe_print("[Cache] Reusing cached WT pass logits (skipped WT forward pass).")
            seq_logits = cached["sequence_logits"].to(dev) if cached["sequence_logits"] is not None else None
            embs = cached["embeddings"].to(dev) if cached["embeddings"] is not None else None
            return SimpleNamespace(sequence_logits=seq_logits, embeddings=embs)

        out = compute_fn()
        seq_logits_t = getattr(out, "sequence_logits", None)
        embs_t = getattr(out, "embeddings", None)
        cpu_entry = {
            "sequence_logits": seq_logits_t.detach().cpu() if seq_logits_t is not None else None,
            "embeddings": embs_t.detach().cpu() if embs_t is not None else None,
        }
        _lru_put(self._wt_output_cache, wt_key, cpu_entry, _MAX_WT_OUTPUT_ENTRIES)
        return out

    @contextlib.contextmanager
    def _cached_infer_hooks(
        self,
        model: Any,
        info: Dict[str, Any],
        *,
        optimize_wt_pass: bool,
        mask_strategy: Any,
    ):
        """Temporarily accelerate ``preprocess_structure`` and the unmasked WT pass inside ``infer_mutants``."""
        import esm_msr.inference as inf_mod

        real_preprocess = inf_mod.preprocess_structure
        real_get_outputs = model._get_esm3_outputs
        model_key = info["model_key"]
        eff_backbone = info["eff_backbone"]
        dtype_str = info["dtype_str"]
        device = info["device"]

        wt_mask_strat = mask_strategy.get("wt") if isinstance(mask_strategy, dict) else mask_strategy
        enable_wt_cache = bool(optimize_wt_pass and wt_mask_strat is None)
        state: Dict[str, Any] = {"struct_key": None, "wt_seq_tokens": None, "wt_intercepted": False}

        def _wrapped_preprocess(
            m, pdb_path, chain, dev, backbone_mutation,
            assert_wt=False, assert_mut=False, mask_ctx=False, mask_struct_only=False,
        ):
            s_key, res = self._get_preprocessed_structure(
                real_preprocess,
                m,
                pdb_path,
                chain,
                dev,
                backbone_mutation,
                assert_wt=assert_wt,
                assert_mut=assert_mut,
                mask_ctx=mask_ctx,
                mask_struct_only=mask_struct_only,
                eff_backbone=eff_backbone,
                dtype_str=dtype_str,
            )
            state["struct_key"] = s_key
            state["wt_seq_tokens"] = res[0].detach().cpu() if hasattr(res[0], "detach") else None
            return res

        def _wrapped_get_outputs(
            sequence_tokens, structure_coords=None, structure_tokens=None, per_res_plddt=None, active_model=None
        ):
            import torch

            wt_toks = state["wt_seq_tokens"]
            seq_matches_wt = False
            if wt_toks is not None and sequence_tokens is not None:
                if sequence_tokens is wt_toks:
                    seq_matches_wt = True
                elif tuple(getattr(sequence_tokens, "shape", ())) == tuple(getattr(wt_toks, "shape", ())):
                    if (
                        hasattr(torch, "is_tensor")
                        and hasattr(torch, "equal")
                        and torch.is_tensor(sequence_tokens)
                        and torch.is_tensor(wt_toks)
                    ):
                        seq_matches_wt = bool(torch.equal(sequence_tokens.detach().cpu(), wt_toks))
                    elif hasattr(sequence_tokens, "tolist") and hasattr(wt_toks, "tolist"):
                        seq_matches_wt = sequence_tokens.tolist() == wt_toks.tolist()
            if (
                enable_wt_cache
                and not state["wt_intercepted"]
                and active_model is None
                and state["struct_key"] is not None
                and seq_matches_wt
            ):
                state["wt_intercepted"] = True
                return self._get_or_compute_wt_output(
                    model_key,
                    state["struct_key"],
                    device,
                    lambda: real_get_outputs(
                        sequence_tokens, structure_coords, structure_tokens, per_res_plddt, active_model=None
                    ),
                )
            return real_get_outputs(
                sequence_tokens, structure_coords, structure_tokens, per_res_plddt, active_model=active_model
            )

        inf_mod.preprocess_structure = _wrapped_preprocess
        model._get_esm3_outputs = _wrapped_get_outputs
        try:
            yield
        finally:
            inf_mod.preprocess_structure = real_preprocess
            model._get_esm3_outputs = real_get_outputs

    def run_inference_argv(self, argv: Sequence[str], cwd: Optional[str] = None) -> Tuple[str, bool]:
        """Execute ``src/esm_msr/inference.py`` logic in-process using the cached model.

        Returns ``(output_csv_path, cache_hit)``.
        """
        import pandas as pd
        from esm_msr.inference import infer_mutants
        from esm_msr.preprocess import download_pdb, generate_screening_df, standardize_input_df

        parser = build_inference_arg_parser()
        args = parser.parse_args(list(argv))

        if args.screen_residues and args.screen_residues_except:
            raise AssertionError("Error: --screen_residues and --screen_residues_except cannot be used at the same time.")
        has_screen_args = args.screen_residues is not None or args.screen_residues_except is not None
        if args.input_csv and args.mutations:
            raise AssertionError("Error: --input_csv and --mutations cannot be used at the same time.")
        if has_screen_args and args.mutations:
            raise AssertionError("Error: --mutations cannot be used with --screen_residues or --screen_residues_except.")
        if has_screen_args and args.input_csv:
            raise AssertionError("Error: --input_csv cannot be used with --screen_residues or --screen_residues_except.")

        prev_cwd = os.getcwd()
        if cwd and os.path.isdir(cwd):
            os.chdir(cwd)
        try:
            target_pdb = args.pdb_file
            target_chain = args.chain
            input_df = None

            if args.input_csv:
                if not os.path.isfile(args.input_csv):
                    raise AssertionError(f"Input CSV file does not exist: {args.input_csv}")
                input_df = pd.read_csv(args.input_csv, dtype={"chain": str})
                required_cols = {"pdb_file", "code", "chain"}
                if not required_cols.issubset(input_df.columns):
                    raise AssertionError(
                        f"Input CSV missing required base columns. Expected: {required_cols}. Found: {set(input_df.columns)}"
                    )
                input_df["chain"] = input_df["chain"].astype(str).str.strip()
                unique_structs = input_df[["pdb_file", "chain"]].drop_duplicates()
                if len(unique_structs) > 1:
                    raise AssertionError("This script processes one structure per execution. Found multiple in CSV.")
                target_pdb = unique_structs["pdb_file"].iloc[0]
                target_chain = str(unique_structs["chain"].iloc[0]).strip()

            if not target_pdb:
                if args.code and args.chain:
                    dl_res = download_pdb(args.code, output_dir="./data/structures", file_format="pdb", get_fasta=True)
                    if not dl_res.get("pdb"):
                        raise AssertionError(f"Failed to download PDB {args.code}. Provide a valid --pdb_file.")
                    target_pdb = dl_res["pdb"]
                else:
                    raise AssertionError("Either --input_csv, or --pdb_file, or both --code and --chain must be provided.")

            original_pdb_path = target_pdb
            original_target_chain = target_chain

            prep_pdb, prep_chain = self.get_or_prepare_pdb(
                target_pdb,
                target_chain,
                skip_fix_noncanonical=bool(args.skip_fix_noncanonical),
                model_missing_regions=bool(args.model_missing_regions),
                renumber_pdb=bool(args.renumber_pdb),
            )
            target_pdb = prep_pdb
            target_chain = prep_chain
            args.pdb_file = target_pdb
            args.chain = target_chain
            if input_df is not None:
                input_df["pdb_file"] = target_pdb
                input_df["chain"] = target_chain

            if input_df is not None:
                input_df = standardize_input_df(input_df, args.backbone_mutation)
            else:
                input_df = generate_screening_df(args)

            model, info, cache_hit = self.resolve_and_get_model(args)

            logging.info(f"Starting inference for {len(input_df)} mutations...")
            with self._cached_infer_hooks(
                model,
                info,
                optimize_wt_pass=not bool(args.no_optimize_wt_pass),
                mask_strategy=info["eff_mask_strategy"],
            ):
                results_df = infer_mutants(
                    model=model,
                    df=input_df,
                    batch_size=args.batch_size,
                    device=info["device"],
                    backbone_mutation=args.backbone_mutation,
                    optimize_wt_pass=not bool(args.no_optimize_wt_pass),
                    quiet=False,
                    skip_additive=bool(args.skip_additive),
                    skip_reverse=bool(args.skip_reverse),
                    mask_strategy=info["eff_mask_strategy"],
                    calculate_distances=bool(args.calculate_distances),
                    gate_singles_epistasis=bool(args.gate_singles_epistasis),
                )

            out_csv = os.path.abspath(args.output_csv)
            if results_df.empty:
                logging.warning("No valid results were produced. Check your inputs or mut_type formatting.")
            else:
                if original_target_chain is not None and str(original_target_chain) != str(target_chain):
                    results_df["chain"] = str(original_target_chain)
                    results_df["pdb_file"] = str(original_pdb_path)
                out_parent = os.path.dirname(out_csv)
                if out_parent:
                    os.makedirs(out_parent, exist_ok=True)
                results_df.to_csv(out_csv, index=False)
                logging.info(f"Successfully saved {len(results_df)} inference predictions to {out_csv}.")
            return out_csv, cache_hit
        finally:
            if os.path.isdir(prev_cwd):
                os.chdir(prev_cwd)

    def _make_combinatorial_provider(self) -> Tuple[Callable, Dict[str, bool]]:
        """Build a ``model_provider`` callback for ``combinatorial_screen.main`` backed by this cache."""
        hit_tracker = {"cache_hit": False}

        def _provider(args: argparse.Namespace) -> Tuple[Any, Dict[str, Any]]:
            import esm_msr.inference as inf_mod

            model, info, cache_hit = self.resolve_and_get_model(args)
            hit_tracker["cache_hit"] = bool(cache_hit)
            real_preprocess = inf_mod.preprocess_structure
            state: Dict[str, Any] = {"struct_key": None}

            def _preprocess_cached(
                m, pdb_path, chain, dev, backbone_mutation=None,
                assert_wt=False, assert_mut=False, mask_ctx=False, mask_struct_only=False,
            ):
                s_key, res = self._get_preprocessed_structure(
                    real_preprocess,
                    m,
                    pdb_path,
                    chain,
                    dev,
                    backbone_mutation,
                    assert_wt=assert_wt,
                    assert_mut=assert_mut,
                    mask_ctx=mask_ctx,
                    mask_struct_only=mask_struct_only,
                    eff_backbone=info["eff_backbone"],
                    dtype_str=info["dtype_str"],
                )
                state["struct_key"] = s_key
                return res

            def _wt_out_cached(m, seq_toks, coords, struct_toks, plddt):
                if state["struct_key"] is None:
                    return m._get_esm3_outputs(seq_toks, coords, struct_toks, plddt)
                return self._get_or_compute_wt_output(
                    info["model_key"],
                    state["struct_key"],
                    info["device"],
                    lambda: m._get_esm3_outputs(seq_toks, coords, struct_toks, plddt),
                )

            return model, {
                "device": info["device"],
                "eff_mask_strategy": info["eff_mask_strategy"],
                "eff_backbone": info["eff_backbone"],
                "preprocess_structure_fn": _preprocess_cached,
                "get_wt_output_fn": _wt_out_cached,
            }

        return _provider, hit_tracker

    def run_job(self, runner: str, argv: Sequence[str], cwd: Optional[str] = None) -> Dict[str, Any]:
        """Dispatch one screening job (``inference``, ``backbone_screen``, ``fast_doubles``, ``combinatorial_screen``)."""
        t0 = time.perf_counter()
        runner_norm = str(runner or "inference").strip().lower()
        cache_hit = False
        out_csv = ""
        for idx, tok in enumerate(argv):
            if tok == "--output_csv" and idx + 1 < len(argv):
                out_csv = str(argv[idx + 1])
                break

        prev_cwd = os.getcwd()
        if cwd and os.path.isdir(cwd):
            os.chdir(cwd)
        try:
            if runner_norm == "inference":
                out_csv, cache_hit = self.run_inference_argv(argv, cwd=cwd)
            elif runner_norm == "backbone_screen":
                import backbone_screen

                hits: List[bool] = []

                def _bb_infer(cmd: Sequence[str], sub_cwd: str, _env: Dict[str, str], label: str) -> None:
                    _safe_print(f"{label} Executing in persistent cached worker...")
                    sub_argv = _extract_inference_argv_from_cmd(cmd)
                    _, hit = self.run_inference_argv(sub_argv, cwd=sub_cwd)
                    hits.append(hit)

                rc = backbone_screen.main(list(argv), run_inference_fn=_bb_infer)
                if rc != 0:
                    raise RuntimeError(f"backbone_screen exited with status {rc}.")
                cache_hit = any(hits)
            elif runner_norm == "fast_doubles":
                import fast_doubles

                hits = []

                def _fd_infer(cmd: Sequence[str], sub_cwd: str, _env: Dict[str, str], label: str) -> None:
                    _safe_print(f"{label} Executing in persistent cached worker...")
                    sub_argv = _extract_inference_argv_from_cmd(cmd)
                    _, hit = self.run_inference_argv(sub_argv, cwd=sub_cwd)
                    hits.append(hit)

                rc = fast_doubles.main(list(argv), run_inference_fn=_fd_infer)
                if rc != 0:
                    raise RuntimeError(f"fast_doubles exited with status {rc}.")
                cache_hit = any(hits)
            elif runner_norm == "combinatorial_screen":
                import combinatorial_screen

                provider, hit_tracker = self._make_combinatorial_provider()

                def _comb_prep(src_pdb: str, chain: str, skip_fix: bool) -> Tuple[str, str]:
                    return self.get_or_prepare_pdb(src_pdb, chain, skip_fix_noncanonical=skip_fix)

                rc = combinatorial_screen.main(
                    list(argv), model_provider=provider, prepare_pdb_fn=_comb_prep
                )
                if rc != 0:
                    raise RuntimeError(f"combinatorial_screen exited with status {rc}.")
                cache_hit = bool(hit_tracker["cache_hit"])
            else:
                raise ValueError(f"Unsupported worker runner '{runner}'.")

            return {
                "ok": True,
                "exit_code": 0,
                "output_csv": out_csv,
                "cache_hit": bool(cache_hit),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": "",
            }
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            if code == 0:
                return {
                    "ok": True,
                    "exit_code": 0,
                    "output_csv": out_csv,
                    "cache_hit": bool(cache_hit),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "error": "",
                }
            msg = f"Argument/exit error (code={code})"
            _safe_print(f"[ERROR] {msg}")
            return {
                "ok": False,
                "exit_code": code,
                "output_csv": out_csv,
                "cache_hit": bool(cache_hit),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": msg,
            }
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            tb_str = traceback.format_exc()
            _safe_print(tb_str.rstrip("\n"))
            # Reclaim CUDA allocator fragments if OOM occurred so next run can recover
            if "out of memory" in err_text.lower():
                gc.collect()
                _empty_accelerator_cache()
            return {
                "ok": False,
                "exit_code": 1,
                "output_csv": out_csv,
                "cache_hit": bool(cache_hit),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": err_text,
            }
        finally:
            if os.path.isdir(prev_cwd):
                os.chdir(prev_cwd)


def serve_loop(
    repo_dir: str,
    *,
    in_stream=None,
    session: Optional[ModelCacheSession] = None,
) -> int:
    """Run the JSON-lines stdin command loop until ``shutdown`` or stdin EOF."""
    stream = in_stream if in_stream is not None else sys.stdin
    sess = session if session is not None else ModelCacheSession(repo_dir=repo_dir, emit_events=True)

    emit_worker_event({"event": "ready", "pid": os.getpid(), "work_root": sess._work_root})
    shutdown_ack_sent = False
    try:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                emit_worker_event({"event": "error", "message": f"Malformed JSON request: {exc}"})
                continue

            if not isinstance(req, dict):
                emit_worker_event({"event": "error", "message": "Request must be a JSON object."})
                continue

            cmd = str(req.get("cmd", "")).strip().lower()
            if cmd == "ping":
                emit_worker_event(
                    {
                        "event": "pong",
                        "pid": os.getpid(),
                        "loaded": sess._model is not None,
                        "offloaded": bool(sess._offloaded),
                    }
                )
            elif cmd == "run":
                job_id = str(req.get("job_id", ""))
                runner = str(req.get("runner", "inference"))
                argv = req.get("argv", [])
                cwd = req.get("cwd")
                if not isinstance(argv, list):
                    emit_worker_event(
                        {
                            "event": "job_done",
                            "job_id": job_id,
                            "ok": False,
                            "exit_code": 1,
                            "output_csv": "",
                            "cache_hit": False,
                            "elapsed_s": 0.0,
                            "error": "Request field 'argv' must be a list of strings.",
                        }
                    )
                    continue
                res = sess.run_job(runner=runner, argv=[str(a) for a in argv], cwd=cwd)
                res["event"] = "job_done"
                res["job_id"] = job_id
                emit_worker_event(res)
            elif cmd == "offload":
                sess.offload_to_cpu()
            elif cmd == "unload":
                sess.unload(reason=str(req.get("reason", "user request")))
            elif cmd == "shutdown":
                sess.unload(reason="shutdown")
                emit_worker_event({"event": "shutdown_ack"})
                shutdown_ack_sent = True
                break
            else:
                emit_worker_event({"event": "error", "message": f"Unknown worker command: '{cmd}'."})
    finally:
        if session is None:
            if shutdown_ack_sent:
                prev_emit = sess.emit_events
                sess.emit_events = False
                try:
                    sess.close()
                finally:
                    sess.emit_events = prev_emit
            else:
                sess.close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        stream=sys.stdout,
        force=True,
    )

    parser = argparse.ArgumentParser(description="Persistent model-caching worker for ChimeraX-ESM-MSR.")
    parser.add_argument("--repo_dir", type=str, required=True, help="Path to esm-msr repository root.")
    args = parser.parse_args(argv)
    return serve_loop(repo_dir=args.repo_dir)


if __name__ == "__main__":
    raise SystemExit(main())
