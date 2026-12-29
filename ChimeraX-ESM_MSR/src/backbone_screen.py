#!/usr/bin/env python3
"""Fixed backbone-mutation resolver and Mode 1/2 screening runner for ChimeraX-ESM-MSR.

Supports two scoring reference frames for pre-specified fixed mutations ``B``:
  1. ``background`` (default, Mutated background): applies ``B`` to the input reference
     sequence (``S_0 -> S_0 + B``) on the wild-type PDB backbone via ``inference.py --backbone_mutation``,
     scoring additional mutations ``M`` as conditional ``ΔΔG(M | B) = ΔG(S_0 + B + M) - ΔG(S_0 + B)``.
     Even fast 1-pass WT-view singles capture conditional interactions with ``B``.
  2. ``wt`` (Original WT compound): keeps the wild-type sequence ``S_0`` untouched and prepends ``B``
     to every evaluated variant (``B:M``), scoring total ``ΔΔG(B + M | S_0)`` relative to the original WT
     and directly exposing epistasis between ``B`` and additional single/multi mutations in Dual-view.

In both modes, positions carrying fixed backbone mutations are locked:
  - Full Screen (Mode 1) and Fast Top-N (Mode 3) automatically exclude fixed positions.
  - Direct Mutations (Mode 2) and Combinatorial Screen (Mode 4) reject overlaps explicitly.

This module runs in the user's ESM-MSR inference Python environment (never imported by
ChimeraX's zero-dependency GUI runtime).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

CANONICAL_AAS: Tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_AA_SET: FrozenSet[str] = frozenset(CANONICAL_AAS)
_MUT_TOKEN_RE = re.compile(r"^([A-Za-z])(-?\d+)([A-Za-z]?)([A-Za-z])$")
_POS_TOKEN_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def _safe_print(msg: str) -> None:
    """Print to stdout without crashing on non-UTF-8 consoles (e.g. Windows cp1252)."""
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


def normalize_pdb_pos(raw: str) -> str:
    """Normalize a PDB residue index token (e.g. ' -2 ', '15a') -> '-2', '15A'."""
    m = _POS_TOKEN_RE.match(str(raw or "").strip())
    if not m:
        raise ValueError(
            f"Invalid PDB residue position '{raw}'. Expected an integer with optional insertion code (e.g. 12, -2, 15A)."
        )
    return f"{int(m.group(1))}{m.group(2).upper()}"


def parse_backbone_spec(spec: str) -> List[Tuple[str, str, str]]:
    """Parse pre-specified PDB-numbered backbone mutations into ``[(wt, pdb_pos, mut), ...]``.

    Accepts ``:``, ``,``, ``;``, or whitespace as delimiters (e.g. ``'A12C:D15E'`` or ``'G-2A, A15AC'``).
    Validates canonical 20 amino acids, non-synonymous mutations, and unique PDB positions.
    """
    raw = str(spec or "").strip()
    if not raw:
        return []
    tokens: List[Tuple[str, str, str]] = []
    seen_pos: Dict[str, str] = {}
    for tok in re.split(r"[:,\s;]+", raw):
        t = tok.strip()
        if not t:
            continue
        m = _MUT_TOKEN_RE.match(t)
        if not m:
            raise ValueError(
                f"Invalid backbone mutation '{t}'. Expected PDB format like A12C, G-2A, or A15AC."
            )
        wt, num_s, ic, mt = m.groups()
        wt_u, mt_u = wt.upper(), mt.upper()
        if wt_u not in CANONICAL_AA_SET or mt_u not in CANONICAL_AA_SET:
            raise ValueError(
                f"Non-standard amino acid in backbone mutation '{t}'. Expected 20 standard amino acids."
            )
        if wt_u == mt_u:
            raise ValueError(
                f"Synonymous backbone mutation '{t}' has identical wild-type and mutant residue '{wt_u}'."
            )
        pos_norm = f"{int(num_s)}{ic.upper()}"
        mut_norm = f"{wt_u}{pos_norm}{mt_u}"
        if pos_norm in seen_pos:
            raise ValueError(
                f"Duplicate backbone mutation position {pos_norm} ('{mut_norm}' conflicts with '{seen_pos[pos_norm]}')."
            )
        seen_pos[pos_norm] = mut_norm
        tokens.append((wt_u, pos_norm, mt_u))
    return tokens


@dataclass(frozen=True)
class ResolvedBackbone:
    """Validated backbone mutations mapped to both PDB labels and 1-based sequence indices."""

    pdb_str: str
    seq_str: str
    mut_tuples: Tuple[Tuple[str, int, str], ...]
    pdb_tokens: Tuple[Tuple[str, str, str], ...]
    seq_positions: FrozenSet[int]
    pdb_positions: FrozenSet[str]


def resolve_backbone_mutations(
    spec: str,
    wt_seq: str,
    seq_to_pdb: Dict[int, str],
    pdb_to_seq: Dict[str, int],
    *,
    chain: str = "",
) -> ResolvedBackbone:
    """Validate PDB-numbered backbone mutations against a chain sequence and return canonical mappings."""
    parsed = parse_backbone_spec(spec)
    if not parsed:
        raise ValueError("Backbone mutation specification is empty.")

    chain_note = f" on chain '{chain}'" if chain else ""
    entries: List[Tuple[int, str, str, str]] = []
    seen_seq: Dict[int, str] = {}

    for wt_u, pdb_pos, mt_u in parsed:
        seq_pos = pdb_to_seq.get(pdb_pos)
        if seq_pos is None:
            raise ValueError(
                f"Backbone mutation position '{pdb_pos}' (from '{wt_u}{pdb_pos}{mt_u}') was not found{chain_note}."
            )
        if seq_pos < 1 or seq_pos > len(wt_seq):
            raise ValueError(
                f"Backbone mutation position '{pdb_pos}' mapped to out-of-range index {seq_pos} (len={len(wt_seq)})."
            )
        actual_wt = wt_seq[seq_pos - 1].upper()
        if actual_wt not in CANONICAL_AA_SET:
            raise ValueError(
                f"Backbone mutation site {pdb_pos} has non-standard residue '{actual_wt}' in structure{chain_note}."
            )
        if actual_wt != wt_u:
            raise ValueError(
                f"Backbone mutation '{wt_u}{pdb_pos}{mt_u}' mismatches structure{chain_note}: "
                f"expected wild-type '{wt_u}' at position {pdb_pos}, found '{actual_wt}'."
            )
        if seq_pos in seen_seq:
            raise ValueError(
                f"Duplicate backbone mutation at sequence index {seq_pos} ('{wt_u}{pdb_pos}{mt_u}' conflicts with '{seen_seq[seq_pos]}')."
            )
        seen_seq[seq_pos] = f"{wt_u}{pdb_pos}{mt_u}"
        canon_pdb = str(seq_to_pdb.get(seq_pos, pdb_pos))
        entries.append((int(seq_pos), wt_u, canon_pdb, mt_u))

    entries.sort(key=lambda item: item[0])
    mut_tuples = tuple((wt_u, sp, mt_u) for sp, wt_u, _, mt_u in entries)
    pdb_tokens = tuple((wt_u, pdb_p, mt_u) for _, wt_u, pdb_p, mt_u in entries)
    seq_str = ":".join(f"{wt_u}{sp}{mt_u}" for sp, wt_u, _, mt_u in entries)
    pdb_str = ":".join(f"{wt_u}{pdb_p}{mt_u}" for _, wt_u, pdb_p, mt_u in entries)
    return ResolvedBackbone(
        pdb_str=pdb_str,
        seq_str=seq_str,
        mut_tuples=mut_tuples,
        pdb_tokens=pdb_tokens,
        seq_positions=frozenset(sp for sp, _, _, _ in entries),
        pdb_positions=frozenset(pdb_p for _, _, pdb_p, _ in entries),
    )


def apply_backbone_to_seq(wt_seq: str, resolved: ResolvedBackbone) -> str:
    """Return ``wt_seq`` with all resolved fixed backbone mutations applied."""
    chars = list(wt_seq)
    for wt_u, sp, mt_u in resolved.mut_tuples:
        if chars[sp - 1].upper() != wt_u:
            raise ValueError(
                f"Expected '{wt_u}' at 1-based position {sp}, found '{chars[sp - 1]}'."
            )
        chars[sp - 1] = mt_u
    return "".join(chars)


def combine_with_backbone(
    mut_tuples: Sequence[Tuple[str, int, str]],
    resolved: ResolvedBackbone,
    seq_to_pdb: Dict[int, str],
) -> Tuple[Tuple[Tuple[str, int, str], ...], str, str]:
    """Merge additional mutations with fixed backbone mutations sorted by sequence index.

    Raises ``ValueError`` if any additional mutation targets a fixed backbone position.
    """
    overlaps = [
        f"{wt_u}{seq_to_pdb.get(sp, sp)}{mt_u}"
        for wt_u, sp, mt_u in mut_tuples
        if sp in resolved.seq_positions
    ]
    if overlaps:
        raise ValueError(
            f"Mutation(s) {', '.join(overlaps)} overlap fixed backbone mutation position(s) "
            f"({resolved.pdb_str}). Remove the overlapping position or clear Backbone Muts."
        )
    merged = sorted(list(resolved.mut_tuples) + list(mut_tuples), key=lambda t: int(t[1]))
    renum_str = ":".join(f"{w}{p}{m}" for w, p, m in merged)
    pdb_str = ":".join(f"{w}{seq_to_pdb[p]}{m}" for w, p, m in merged)
    return tuple(merged), renum_str, pdb_str


def build_backbone_screening_df(
    *,
    wt_seq: str,
    seq_to_pdb: Dict[int, str],
    pdb_to_seq: Dict[str, int],
    resolved_bb: ResolvedBackbone,
    backbone_ref: str,
    pdb_file: str,
    code: str,
    chain: str,
    mode: str = "singles",
    screen_residues: Optional[str] = None,
    screen_residues_except: Optional[str] = None,
    mutations: Optional[str] = None,
    distance_threshold: float = -1.0,
    dist_matrix: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Build a validated Mode 1 or Mode 2 screening DataFrame with fixed backbone positions locked.

    - In ``background`` mode, rows contain additional mutations ``M`` to score on ``S_0 + B``.
    - In ``wt`` mode, rows contain compound mutations ``B:M`` sorted by sequence index to score on ``S_0``.
    """
    ref_norm = str(backbone_ref or "background").strip().lower()
    if ref_norm not in ("background", "wt"):
        raise ValueError(f"Invalid backbone_ref '{backbone_ref}'. Expected 'background' or 'wt'.")

    mut_list_renum: List[str] = []
    mut_list_pdb: List[str] = []

    def _emit(muts: Sequence[Tuple[str, int, str]]) -> None:
        ordered = sorted(muts, key=lambda t: int(t[1]))
        if ref_norm == "wt":
            _, r_str, p_str = combine_with_backbone(ordered, resolved_bb, seq_to_pdb)
        else:
            r_str = ":".join(f"{w}{p}{m}" for w, p, m in ordered)
            p_str = ":".join(f"{w}{seq_to_pdb[p]}{m}" for w, p, m in ordered)
        mut_list_renum.append(r_str)
        mut_list_pdb.append(p_str)

    if mutations:
        raw_mutations = [m.strip() for m in str(mutations).split(",") if m.strip()]
        if not raw_mutations:
            raise ValueError("Direct mutations list is empty.")
        seen_emitted: Set[str] = set()
        for m_str in raw_mutations:
            parsed_muts: List[Tuple[str, int, str]] = []
            seen_seq: Dict[int, str] = {}
            for raw_single in m_str.split(":"):
                single_m = raw_single.strip()
                m = _MUT_TOKEN_RE.match(single_m)
                if not m:
                    raise ValueError(
                        f"Invalid mutation format: '{single_m}' in '{m_str}'. Expected e.g. A12C or A12C:D15E."
                    )
                wt_u = m.group(1).upper()
                pos_norm = f"{int(m.group(2))}{m.group(3).upper()}"
                mt_u = m.group(4).upper()
                if wt_u == mt_u:
                    raise ValueError(f"Synonymous mutation '{single_m}' has identical wild-type and mutant amino acid '{wt_u}'.")
                if wt_u not in CANONICAL_AA_SET or mt_u not in CANONICAL_AA_SET:
                    raise ValueError(f"Invalid amino acid in '{single_m}'. Expected 20 standard amino acids.")
                if pos_norm not in pdb_to_seq:
                    raise ValueError(f"PDB position {pos_norm} from target mutation '{single_m}' not found in chain '{chain}'.")
                seq_pos = pdb_to_seq[pos_norm]
                if seq_pos in resolved_bb.seq_positions:
                    raise ValueError(
                        f"Direct mutation '{single_m}' targets fixed backbone position {pos_norm} "
                        f"(locked by '{resolved_bb.pdb_str}'). Remove '{single_m}' or clear Backbone Muts."
                    )
                actual_wt = wt_seq[seq_pos - 1].upper()
                if actual_wt not in CANONICAL_AA_SET:
                    raise ValueError(
                        f"Wild-type residue at PDB position {pos_norm} is non-standard ('{actual_wt}') and cannot be mutated."
                    )
                if wt_u != actual_wt:
                    raise ValueError(
                        f"Mismatched wild-type residue for PDB position {pos_norm}. Input says {wt_u}, structure has {actual_wt}."
                    )
                if seq_pos in seen_seq:
                    raise ValueError(
                        f"Duplicate mutation position {pos_norm} in multi-mutant '{m_str}' (conflicts with '{seen_seq[seq_pos]}')."
                    )
                seen_seq[seq_pos] = single_m
                parsed_muts.append((wt_u, seq_pos, mt_u))
            ordered = sorted(parsed_muts, key=lambda t: int(t[1]))
            if ref_norm == "wt":
                _, r_str, p_str = combine_with_backbone(ordered, resolved_bb, seq_to_pdb)
            else:
                r_str = ":".join(f"{w}{p}{m}" for w, p, m in ordered)
                p_str = ":".join(f"{w}{seq_to_pdb[p]}{m}" for w, p, m in ordered)
            if r_str not in seen_emitted:
                seen_emitted.add(r_str)
                mut_list_renum.append(r_str)
                mut_list_pdb.append(p_str)
    else:
        if screen_residues and screen_residues_except:
            raise ValueError("--screen_residues and --screen_residues_except are mutually exclusive.")
        if screen_residues:
            req_res = [normalize_pdb_pos(r) for r in str(screen_residues).split(",") if r.strip()]
            raw_positions: List[int] = []
            for r in req_res:
                if r not in pdb_to_seq:
                    raise ValueError(f"Residue '{r}' requested in --screen_residues was not found in chain '{chain}'.")
                raw_positions.append(pdb_to_seq[r])
            raw_positions = sorted(set(raw_positions))
        elif screen_residues_except:
            exc_res = [normalize_pdb_pos(r) for r in str(screen_residues_except).split(",") if r.strip()]
            exc_set: Set[int] = set()
            for r in exc_res:
                if r not in pdb_to_seq:
                    raise ValueError(f"Residue '{r}' requested in --screen_residues_except was not found in chain '{chain}'.")
                exc_set.add(pdb_to_seq[r])
            raw_positions = [i + 1 for i in range(len(wt_seq)) if (i + 1) not in exc_set]
        else:
            raw_positions = [i + 1 for i in range(len(wt_seq))]

        locked_skipped = [seq_to_pdb[p] for p in raw_positions if p in resolved_bb.seq_positions]
        target_positions = [
            p for p in raw_positions
            if p not in resolved_bb.seq_positions and wt_seq[p - 1].upper() in CANONICAL_AA_SET
        ]
        if locked_skipped:
            _safe_print(
                f"[Backbone] Locked fixed backbone position(s) {', '.join(locked_skipped)} "
                f"(excluded from mutation screening)."
            )
        if not target_positions:
            raise ValueError(
                f"No screenable non-fixed residue positions remain after locking fixed backbone mutation(s) "
                f"({resolved_bb.pdb_str})."
            )

        modes = ["singles", "doubles"] if mode == "singles+doubles" else [mode]
        if "singles" in modes:
            for pos in target_positions:
                wt_aa = wt_seq[pos - 1].upper()
                for mut_aa in CANONICAL_AAS:
                    if mut_aa != wt_aa:
                        _emit([(wt_aa, pos, mut_aa)])

        if "doubles" in modes:
            pairs = list(itertools.combinations(target_positions, 2))
            if distance_threshold is not None and float(distance_threshold) > 0.0:
                if dist_matrix is None:
                    raise ValueError("dist_matrix is required when distance_threshold > 0.")
                valid_pairs: List[Tuple[int, int]] = []
                for pos1, pos2 in pairs:
                    # dist_matrix from compute_pairwise_heavy_atom_dist_matrix(coords_unpadded) is 0-based [L, L]
                    d_val = float(dist_matrix[pos1 - 1, pos2 - 1])
                    if np.isfinite(d_val) and d_val <= float(distance_threshold):
                        valid_pairs.append((pos1, pos2))
                pairs = valid_pairs
            for pos1, pos2 in pairs:
                wt1 = wt_seq[pos1 - 1].upper()
                wt2 = wt_seq[pos2 - 1].upper()
                for mut1 in CANONICAL_AAS:
                    if mut1 == wt1:
                        continue
                    for mut2 in CANONICAL_AAS:
                        if mut2 == wt2:
                            continue
                        _emit([(wt1, pos1, mut1), (wt2, pos2, mut2)])

    if not mut_list_renum:
        raise ValueError("Generated mutation list is empty after applying filters and locked backbone positions.")

    return pd.DataFrame(
        {
            "pdb_file": pdb_file,
            "code": code,
            "chain": chain,
            "mut_type_renumbered": mut_list_renum,
            "mut_type_pdb": mut_list_pdb,
        }
    )


def _common_model_args(args: argparse.Namespace) -> List[str]:
    margs = [
        "--device", args.device,
        "--model_dtype", args.model_dtype,
        "--batch_size", str(args.batch_size),
    ]
    if args.backbone:
        margs.extend(["--backbone", args.backbone])
    if args.zero_shot:
        margs.append("--zero_shot")
    if args.checkpoint_path:
        ckpt_arg = (
            args.checkpoint_path
            if str(args.checkpoint_path).strip().lower().startswith("hf://")
            else os.path.abspath(os.path.expanduser(args.checkpoint_path))
        )
        margs.extend(["--checkpoint_path", ckpt_arg])
    if args.lora_alpha_wt is None and args.lora_alpha_mt is None:
        margs.extend(["--sigma", str(0.0 if args.zero_shot else args.sigma)])
    else:
        margs.extend(["--sigma", str(args.sigma)])
        if args.lora_alpha_wt is not None:
            margs.extend(["--lora_alpha_wt", str(args.lora_alpha_wt)])
        if args.lora_alpha_mt is not None:
            margs.extend(["--lora_alpha_mt", str(args.lora_alpha_mt)])
    if args.lora_config:
        margs.extend(["--lora_config", os.path.abspath(os.path.expanduser(args.lora_config))])
    if args.hparams_path:
        margs.extend(["--hparams_path", os.path.abspath(os.path.expanduser(args.hparams_path))])
    if args.base_model_loc:
        margs.extend(["--base_model_loc", os.path.abspath(os.path.expanduser(args.base_model_loc))])
    if args.mask_strategy:
        margs.extend(["--mask_strategy", args.mask_strategy])
    if args.mask_strategy_wt:
        margs.extend(["--mask_strategy_wt", args.mask_strategy_wt])
    if args.mask_strategy_mt:
        margs.extend(["--mask_strategy_mt", args.mask_strategy_mt])
    if args.plddt_mode:
        margs.extend(["--plddt_mode", args.plddt_mode])
    if args.disable_calibration:
        margs.append("--disable_calibration")
    if args.cal_scale_wt is not None:
        margs.extend(["--cal_scale_wt", str(args.cal_scale_wt)])
    if args.cal_bias_wt is not None:
        margs.extend(["--cal_bias_wt", str(args.cal_bias_wt)])
    if args.cal_scale_mt is not None:
        margs.extend(["--cal_scale_mt", str(args.cal_scale_mt)])
    if args.cal_bias_mt is not None:
        margs.extend(["--cal_bias_mt", str(args.cal_bias_mt)])
    return margs


def _run_subprocess_streaming(cmd: Sequence[str], cwd: str, env: Dict[str, str], label: str) -> None:
    _safe_print(f"{label} Command: {' '.join(cmd)}")
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _safe_print(line.rstrip("\r\n"))
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}.")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fixed backbone-mutation screening runner for ESM-MSR (Modes 1 & 2)."
    )
    p.add_argument("--repo_dir", type=str, required=True, help="Path to esm-msr repository root.")
    p.add_argument("--pdb_file", type=str, required=True, help="Path to input PDB/mmCIF structure.")
    p.add_argument("--code", type=str, default="protein", help="Protein code identifier.")
    p.add_argument("--chain", type=str, default="A", help="Target chain ID.")
    p.add_argument("--output_csv", type=str, required=True, help="Path to output CSV.")
    p.add_argument(
        "--backbone_mutation",
        type=str,
        required=True,
        help="PDB-numbered fixed backbone mutation(s) (e.g. A12C or A12C:D15E or G-2A:A15AC).",
    )
    p.add_argument(
        "--backbone_ref",
        type=str,
        default="background",
        choices=["background", "wt"],
        help="Reference frame: 'background' (mutated bg ΔΔG(M | B)) or 'wt' (original WT compound ΔΔG(B+M)).",
    )
    p.add_argument("--mode", type=str, choices=["singles", "doubles", "singles+doubles"], default="singles")
    p.add_argument("--screen_residues", type=str, default=None)
    p.add_argument("--screen_residues_except", type=str, default=None)
    p.add_argument("--mutations", type=str, default=None)
    p.add_argument("--distance_threshold", type=float, default=-1.0)
    p.add_argument("--calculate_distances", action="store_true")
    p.add_argument("--skip_reverse", action="store_true")
    p.add_argument("--skip_fix_noncanonical", action="store_true")

    # Model & runtime options (mirrored from inference.py)
    p.add_argument("--backbone", type=str, default=None, choices=["esm3_sm_open_v0", "esmc_600m", "esmc_300m", "esmc_6b"])
    p.add_argument("--zero_shot", action="store_true")
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--lora_config", type=str, default=None)
    p.add_argument("--hparams_path", type=str, default=None)
    p.add_argument("--base_model_loc", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--model_dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--lora_alpha_wt", type=float, default=None)
    p.add_argument("--lora_alpha_mt", type=float, default=None)
    p.add_argument("--mask_strategy", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--mask_strategy_wt", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--mask_strategy_mt", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--plddt_mode", type=str, default=None, choices=["zero", "one", "infer"])
    p.add_argument("--disable_calibration", action="store_true")
    p.add_argument("--cal_scale_wt", type=float, default=None)
    p.add_argument("--cal_bias_wt", type=float, default=None)
    p.add_argument("--cal_scale_mt", type=float, default=None)
    p.add_argument("--cal_bias_mt", type=float, default=None)
    return p


def _prepare_structure_and_mapping(
    pdb_abs: str,
    chain: str,
    work_dir: str,
    repo_src: str,
    skip_fix_noncanonical: bool,
    need_dist_matrix: bool = False,
) -> Tuple[str, str, str, Dict[int, str], Dict[str, int], Optional[np.ndarray]]:
    """Copy/convert PDB/mmCIF, optionally fix non-canonical residues, and return mapping + optional dist matrix."""
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    from esm.utils.structure.protein_chain import ProteinChain
    from esm_msr.preprocess import (
        compute_pairwise_heavy_atom_dist_matrix,
        convert_mmcif_to_pdb,
        fix_noncanonical_residues,
        get_pdb_to_seq_mapping,
        is_mmcif_path,
    )

    work_pdb = os.path.join(work_dir, os.path.basename(pdb_abs))
    shutil.copy2(pdb_abs, work_pdb)
    stage_pdb = work_pdb
    stage_chain = str(chain).strip()

    if is_mmcif_path(work_pdb):
        converted_pdb = os.path.join(work_dir, "input_from_cif.pdb")
        stage_pdb, mapped_chain = convert_mmcif_to_pdb(work_pdb, converted_pdb, target_chain=stage_chain)
        if mapped_chain is not None:
            stage_chain = mapped_chain

    if not skip_fix_noncanonical:
        prep_pdb = os.path.join(work_dir, "input_prep.pdb")
        shutil.copy2(stage_pdb, prep_pdb)
        fix_noncanonical_residues(prep_pdb, prep_pdb, verbose=False)
        stage_pdb = prep_pdb

    chain_obj = ProteinChain.from_pdb(stage_pdb, stage_chain)
    wt_seq = chain_obj.sequence
    if not wt_seq:
        raise RuntimeError(f"Chain '{stage_chain}' contains no amino-acid residues in '{stage_pdb}'.")
    seq_to_pdb, pdb_to_seq = get_pdb_to_seq_mapping(stage_pdb, stage_chain, wt_seq, chain_obj=chain_obj)

    dist_mat = None
    if need_dist_matrix:
        coords_t, _, _ = chain_obj.to_structure_encoder_inputs()
        dist_mat = compute_pairwise_heavy_atom_dist_matrix(coords_t).detach().cpu().numpy()

    return stage_pdb, stage_chain, wt_seq, seq_to_pdb, pdb_to_seq, dist_mat


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    run_inference_fn: Optional[Callable[[Sequence[str], str, Dict[str, str], str], None]] = None,
) -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.screen_residues and args.screen_residues_except:
        parser.error("--screen_residues and --screen_residues_except are mutually exclusive.")
    if args.mutations and (args.screen_residues or args.screen_residues_except):
        parser.error("--mutations cannot be combined with --screen_residues or --screen_residues_except.")

    # Quick syntax check before doing any I/O
    try:
        parsed_bb_raw = parse_backbone_spec(args.backbone_mutation)
    except ValueError as e:
        parser.error(str(e))
    if not parsed_bb_raw:
        parser.error("--backbone_mutation must specify at least one mutation (e.g. A12C or A12C:D15E).")

    repo_dir = os.path.abspath(os.path.expanduser(args.repo_dir))
    repo_src = os.path.join(repo_dir, "src")
    inference_py = os.path.join(repo_src, "esm_msr", "inference.py")
    if not os.path.isfile(inference_py):
        raise FileNotFoundError(f"Could not locate inference.py at '{inference_py}'.")

    pdb_abs = os.path.abspath(os.path.expanduser(args.pdb_file))
    if not os.path.isfile(pdb_abs):
        raise FileNotFoundError(f"Input structure file not found: '{pdb_abs}'.")

    output_csv = os.path.abspath(os.path.expanduser(args.output_csv))
    output_dir = os.path.dirname(output_csv) or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    env = os.environ.copy()
    prev_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{prev_pypath}" if prev_pypath else repo_src
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.perf_counter()
    work_dir = tempfile.mkdtemp(prefix="esm_msr_backbone_screen_")
    try:
        need_dist = (not args.mutations) and (args.mode in ("doubles", "singles+doubles")) and (args.distance_threshold > 0.0)
        stage_pdb, stage_chain, wt_seq, seq_to_pdb, pdb_to_seq, dist_mat = _prepare_structure_and_mapping(
            pdb_abs,
            args.chain,
            work_dir,
            repo_src,
            args.skip_fix_noncanonical,
            need_dist_matrix=need_dist,
        )
        resolved_bb = resolve_backbone_mutations(
            args.backbone_mutation, wt_seq, seq_to_pdb, pdb_to_seq, chain=args.chain
        )
        ref_desc = (
            "mutated background ΔΔG(M | B)"
            if args.backbone_ref == "background"
            else "original WT compound ΔΔG(B + M)"
        )
        _safe_print(
            f"[Backbone] Applying fixed mutation(s) {resolved_bb.pdb_str} "
            f"(seq: {resolved_bb.seq_str}) in {ref_desc} mode..."
        )
        if args.backbone_ref == "wt" and args.skip_reverse:
            _safe_print(
                "[Backbone] WARNING: Original WT compound mode with --skip_reverse (WT-view only) "
                "is strictly additive and cannot capture interactions with fixed backbone mutations."
            )

        input_df = build_backbone_screening_df(
            wt_seq=wt_seq,
            seq_to_pdb=seq_to_pdb,
            pdb_to_seq=pdb_to_seq,
            resolved_bb=resolved_bb,
            backbone_ref=args.backbone_ref,
            pdb_file=stage_pdb,
            code=args.code,
            chain=stage_chain,
            mode=args.mode,
            screen_residues=args.screen_residues,
            screen_residues_except=args.screen_residues_except,
            mutations=args.mutations,
            distance_threshold=args.distance_threshold,
            dist_matrix=dist_mat,
        )
        input_csv = os.path.join(work_dir, "backbone_input.csv")
        raw_out_csv = os.path.join(work_dir, "backbone_raw_out.csv")
        input_df.to_csv(input_csv, index=False)

        cmd = [
            sys.executable, "-u", inference_py,
            "--input_csv", input_csv,
            "--output_csv", raw_out_csv,
            "--skip_fix_noncanonical",
        ] + _common_model_args(args)

        if args.backbone_ref == "background":
            cmd.extend(["--backbone_mutation", resolved_bb.seq_str])
        else:
            # Original WT compound mode: score B+M directly on original WT; --skip_additive
            # avoids 2x redundant isolated-single MT passes while keeping epi_pred exact.
            cmd.append("--skip_additive")

        if args.calculate_distances:
            cmd.append("--calculate_distances")
        if args.skip_reverse:
            cmd.append("--skip_reverse")

        if run_inference_fn is not None:
            run_inference_fn(cmd, work_dir, env, "[Backbone]")
        else:
            _run_subprocess_streaming(cmd, cwd=work_dir, env=env, label="[Backbone]")
        if not os.path.isfile(raw_out_csv):
            raise RuntimeError(f"Inference completed but did not write expected CSV: '{raw_out_csv}'.")

        out_df = pd.read_csv(raw_out_csv, dtype={"chain": str})
        if out_df.empty:
            raise RuntimeError("Inference produced 0 predictions.")

        # Compute min pairwise heavy-atom distance for higher-order (k >= 3) compound variants when requested
        if args.calculate_distances and "mut_type_pdb" in out_df.columns:
            has_k3 = out_df["mut_type_pdb"].astype(str).str.contains(r":.*:").any()
            if has_k3:
                cur_dir = os.path.dirname(os.path.abspath(__file__))
                if cur_dir not in sys.path:
                    sys.path.insert(0, cur_dir)
                from fast_doubles import compute_multi_min_distances

                if "dist" not in out_df.columns:
                    out_df["dist"] = np.nan
                need_mask = out_df["dist"].isna() & out_df["mut_type_pdb"].astype(str).str.contains(":")
                if bool(need_mask.any()):
                    sub_muts = out_df.loc[need_mask, "mut_type_pdb"].astype(str).tolist()
                    out_df.loc[need_mask, "dist"] = compute_multi_min_distances(stage_pdb, stage_chain, sub_muts)

        out_df["pdb_file"] = pdb_abs
        out_df["chain"] = str(args.chain)
        out_df["backbone_mutation"] = resolved_bb.pdb_str
        out_df["backbone_ref"] = str(args.backbone_ref)
        out_df.to_csv(output_csv, index=False)

        _safe_print(
            f"[Done] Wrote {len(out_df):,} backbone-conditioned prediction(s) "
            f"(fixed: {resolved_bb.pdb_str}, ref={args.backbone_ref}) to '{output_csv}' "
            f"in {time.perf_counter() - t0:.1f}s."
        )
        return 0
    finally:
        if os.path.isdir(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
