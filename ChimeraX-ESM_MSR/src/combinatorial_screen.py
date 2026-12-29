#!/usr/bin/env python3
"""Combinatorial Mutational Screen runner for ESM-MSR (Deterministic & MCMC).

Evaluates combinations of mutations across a user-specified set of PDB residue
positions on a single protein structure using either:
  1. **Deterministic (exhaustive)** enumeration over all non-WT combinations of
     orders ``1..max_mutations`` (default ``max_mutations = len(positions)``,
     covering all ``20^k - 1`` non-WT states when all 20 amino acids are allowed).
  2. **Heuristic (batched parallel Metropolis–Hastings MCMC)** with adjustable
     temperature ``T`` (kcal/mol), step count, parallel chain count (scored in
     batched GPU/CPU forward passes), in-memory evaluation cache, exact
     Hastings degree correction when ``max_mutations < k``, and optional seed.

Outputs a unified CSV directly loadable in ChimeraX-ESM-MSR Tab 2
(``Top-M Ranked Pairs``, ``Singles``, ``Ranked Results``, ``Export 2D Heatmap``,
and ``Export Pair Card``).

Usage example:
    python ChimeraX-ESM_MSR/src/combinatorial_screen.py \\
        --repo_dir /path/to/esm-msr \\
        --pdb_file /path/to/protein.pdb \\
        --code MYPROT \\
        --chain A \\
        --positions 12,15,28 \\
        --strategy mcmc \\
        --temperature 0.5 \\
        --mcmc_steps 200 \\
        --mcmc_chains 8 \\
        --output_csv ./myprot_comb_mcmc.csv \\
        --checkpoint_path hf://sareeves96/esm-msr/lora_seed1.safetensors
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

CANONICAL_AAS: Tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_AA_SET: Set[str] = set(CANONICAL_AAS)
_POS_TOKEN_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")

_OUTPUT_COL_ORDER = [
    "pdb_file",
    "code",
    "chain",
    "mut_type_renumbered",
    "mut_type_pdb",
    "n_mut",
    "wt_lora_pred",
    "mt_lora_pred",
    "combined_pred",
    "epi_pred",
    "dist",
    "full_rank",
    "mcmc_visits",
    "mcmc_first_step",
    "backbone_mutation",
    "backbone_ref",
]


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


def parse_positions_spec(spec: str) -> List[str]:
    """Parse a comma/whitespace-separated list of PDB residue positions (e.g. ``'-2, 12, 15A'``).

    Returns deduplicated normalized labels in input order. Raises ``ValueError`` if
    any token is malformed or the list is empty.
    """
    raw = str(spec or "").strip()
    if not raw:
        return []
    tokens = [tok.strip() for tok in re.split(r"[\s,;]+", raw) if tok.strip()]
    seen: Set[str] = set()
    out: List[str] = []
    for tok in tokens:
        m = _POS_TOKEN_RE.match(tok)
        if not m:
            raise ValueError(
                f"Invalid PDB residue position '{tok}'. Expected an integer with optional insertion code (e.g. 12, -2, 15A)."
            )
        norm = f"{int(m.group(1))}{m.group(2).upper()}"
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def combinatorial_space_size(
    n_pos: int,
    max_mutations: Optional[int] = None,
    mut_counts_per_pos: Optional[Sequence[int]] = None,
) -> int:
    """Return exact count of non-WT variants across Hamming orders ``1..min(n_pos, max_mutations)``.

    Uses exact arbitrary-precision integer DP so counts remain exact for any ``n_pos``
    and heterogeneous per-site amino-acid alphabet sizes (e.g. under Cys/Pro filters).
    """
    n = int(n_pos)
    if n <= 0:
        return 0
    m_max = n if (max_mutations is None or int(max_mutations) <= 0) else min(int(max_mutations), n)
    if m_max <= 0:
        return 0
    if mut_counts_per_pos is not None:
        counts = [max(0, int(c)) for c in mut_counts_per_pos]
        if len(counts) != n:
            raise ValueError(f"mut_counts_per_pos length ({len(counts)}) must match n_pos ({n}).")
    else:
        counts = [19] * n
    dp = [0] * (m_max + 1)
    dp[0] = 1
    for c in counts:
        for m in range(m_max, 0, -1):
            dp[m] += dp[m - 1] * c
    return int(sum(dp[1:]))


@dataclass(frozen=True)
class SiteSpec:
    """Single target residue site in a combinatorial screen."""

    seq_pos: int
    pdb_label: str
    wt_aa: str
    mut_aas: Tuple[str, ...]

    @property
    def alphabet(self) -> Tuple[str, ...]:
        """Allowed amino acids at this site: WT first, followed by allowed mutant AAs."""
        return (self.wt_aa,) + self.mut_aas


def build_site_specs(
    seq_positions: Sequence[int],
    wt_seq: str,
    seq_to_pdb: Dict[int, str],
    *,
    exclude_wt_cys: bool = False,
    exclude_wt_pro: bool = False,
    exclude_mut_cys: bool = False,
    exclude_mut_pro: bool = False,
) -> List[SiteSpec]:
    """Build sorted ``SiteSpec`` entries for selected 1-based sequence positions."""
    ex_wt: Set[str] = set()
    if exclude_wt_cys:
        ex_wt.add("C")
    if exclude_wt_pro:
        ex_wt.add("P")
    ex_mut: Set[str] = set()
    if exclude_mut_cys:
        ex_mut.add("C")
    if exclude_mut_pro:
        ex_mut.add("P")

    sites: List[SiteSpec] = []
    for sp in sorted(set(int(p) for p in seq_positions)):
        if sp < 1 or sp > len(wt_seq):
            raise ValueError(f"Sequence position {sp} out of bounds for sequence of length {len(wt_seq)}.")
        wt = wt_seq[sp - 1].upper()
        if wt not in CANONICAL_AA_SET:
            raise ValueError(
                f"Residue {seq_to_pdb.get(sp, sp)} has non-standard amino acid '{wt}' and cannot be combinatorially mutated."
            )
        if wt in ex_wt:
            continue
        muts = tuple(aa for aa in CANONICAL_AAS if aa != wt and aa not in ex_mut)
        if not muts:
            continue
        sites.append(
            SiteSpec(
                seq_pos=sp,
                pdb_label=str(seq_to_pdb[sp]),
                wt_aa=wt,
                mut_aas=muts,
            )
        )
    return sites


def state_to_mutations(
    sites: Sequence[SiteSpec],
    state: Tuple[str, ...],
) -> Tuple[Tuple[Tuple[str, int, str], ...], str, str]:
    """Convert a site-alphabet state tuple into ``(muts_tuple, mut_type_renumbered, mut_type_pdb)``."""
    muts: List[Tuple[str, int, str]] = []
    renum_parts: List[str] = []
    pdb_parts: List[str] = []
    for site, aa in zip(sites, state):
        if aa != site.wt_aa:
            muts.append((site.wt_aa, site.seq_pos, aa))
            renum_parts.append(f"{site.wt_aa}{site.seq_pos}{aa}")
            pdb_parts.append(f"{site.wt_aa}{site.pdb_label}{aa}")
    return tuple(muts), ":".join(renum_parts), ":".join(pdb_parts)


def iter_combinatorial_states(
    sites: Sequence[SiteSpec],
    max_mutations: Optional[int] = None,
) -> Iterator[Tuple[str, ...]]:
    """Yield every non-WT state tuple across Hamming orders ``1..min(k, max_mutations)``."""
    k = len(sites)
    if k == 0:
        return
    m_max = k if (max_mutations is None or int(max_mutations) <= 0) else min(int(max_mutations), k)
    wt_list = [s.wt_aa for s in sites]
    for m in range(1, m_max + 1):
        for chosen in itertools.combinations(range(k), m):
            pools = [sites[i].mut_aas for i in chosen]
            for mut_combo in itertools.product(*pools):
                cur = list(wt_list)
                for idx, aa in zip(chosen, mut_combo):
                    cur[idx] = aa
                yield tuple(cur)


def enumerate_combinatorial_variants(
    sites: Sequence[SiteSpec],
    max_mutations: Optional[int] = None,
) -> List[Tuple[str, ...]]:
    """Materialize all non-WT state tuples across Hamming orders ``1..min(k, max_mutations)``."""
    return list(iter_combinatorial_states(sites, max_mutations=max_mutations))


def _format_progress_bar(prefix: str, done: int, total: int, elapsed: float, extra: str = "") -> str:
    """Format a tqdm-compatible progress line recognized by ChimeraX's ``parse_tqdm_progress``."""
    pct = int(round(100.0 * done / max(1, total)))
    pct = max(0, min(100, pct))
    filled = pct // 10
    bar = "#" * filled + "-" * (10 - filled)
    rate = done / max(elapsed, 1e-6)
    suffix = f" | {extra}" if extra else ""
    return f"{prefix}: {pct:3d}%|{bar}| {done}/{total} [{elapsed:.1f}s, {rate:.1f}it/s]{suffix}"


def _extract_energy(rec: Dict[str, float], score_key: str) -> float:
    val = rec.get(score_key)
    if val is None or not np.isfinite(val):
        for fallback in ("combined_pred", "wt_lora_pred", "mt_lora_pred"):
            fv = rec.get(fallback)
            if fv is not None and np.isfinite(fv):
                return float(fv)
        return float("nan")
    return float(val)


def run_combinatorial_mcmc(
    sites: Sequence[SiteSpec],
    score_batch_fn: Callable[[Sequence[Tuple[str, ...]]], Sequence[Dict[str, float]]],
    *,
    temperature: float = 0.5,
    steps: int = 200,
    n_chains: int = 8,
    max_mutations: Optional[int] = None,
    seed: int = 42,
    initial_cache: Optional[Dict[Tuple[str, ...], Dict[str, float]]] = None,
    wt_record: Optional[Dict[str, float]] = None,
    score_key: str = "combined_pred",
    progress_cb: Optional[Callable[[int, int, float, int, float], None]] = None,
) -> Dict[str, Any]:
    """Run batched parallel Metropolis–Hastings MCMC over the combinatorial sequence space.

    Parameters
    ----------
    sites:
        Ordered list of target ``SiteSpec`` positions.
    score_batch_fn:
        Callable mapping a sequence of non-WT state tuples to dicts containing
        ``wt_lora_pred``, ``mt_lora_pred``, ``combined_pred``, ``epi_pred``.
    temperature:
        Metropolis temperature ``T`` in kcal/mol. ``T > 0`` accepts moves with
        exact Hastings-corrected probability
        ``min(1, (deg(x) / deg(x')) * exp((E(x') - E(x)) / T))``;
        ``T == 0`` performs strict greedy hill climbing (accept iff ``E(x') > E(x)``).
    steps:
        Number of MCMC proposal steps per chain.
    n_chains:
        Number of parallel chains stepped simultaneously in batched forward passes.
    max_mutations:
        Optional Hamming distance cap ``1..len(sites)`` (``None`` or ``<= 0`` means full space ``k``).
    seed:
        Random seed for reproducibility.
    initial_cache:
        Optional pre-evaluated ``state -> scores`` dictionary (e.g. WT/singles cache).
    score_key:
        Score field maximized by MCMC (default ``'combined_pred'``, or ``'wt_lora_pred'`` under ``--skip_reverse``).
    progress_cb:
        Optional callback ``(step, total_steps, best_energy, n_unique_evals, acceptance_rate)``.

    Returns
    -------
    dict with keys:
        ``records`` (non-WT ``state -> score_dict``), ``visit_counts``, ``first_seen_step``,
        ``best_state``, ``best_energy``, ``total_proposals``, ``total_accepted``,
        ``acceptance_rate``, ``cache_hits``, ``model_evals``, ``n_unique_non_wt``.
    """
    k = len(sites)
    if k == 0:
        raise ValueError("sites must be non-empty.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    if n_chains < 1:
        raise ValueError(f"n_chains must be >= 1, got {n_chains}.")

    m_max = k if (max_mutations is None or int(max_mutations) <= 0) else min(int(max_mutations), k)
    if m_max < 1:
        raise ValueError(f"max_mutations must be >= 1, got {max_mutations}.")

    wt_state: Tuple[str, ...] = tuple(s.wt_aa for s in sites)
    alphabets: List[Tuple[str, ...]] = [s.alphabet for s in sites]
    site_deg: List[int] = [len(a) - 1 for a in alphabets]
    full_deg: int = sum(site_deg)
    if full_deg <= 0:
        raise ValueError("No mutable amino acids remain at the specified positions after filtering.")

    rng = random.Random(int(seed))

    def _neighbor_count(state: Tuple[str, ...], n_mut: int) -> int:
        if n_mut < m_max:
            return full_deg
        # At Hamming boundary n_mut == m_max, only currently mutated sites may change
        # (either switching to another mutant AA or reverting to WT).
        return sum(site_deg[i] for i in range(k) if state[i] != wt_state[i])

    def _propose_neighbor(state: Tuple[str, ...], n_mut: int) -> Tuple[Tuple[str, ...], int, int, int]:
        if n_mut < m_max:
            eligible = [i for i in range(k) if site_deg[i] > 0]
            fwd_deg = full_deg
        else:
            eligible = [i for i in range(k) if state[i] != wt_state[i] and site_deg[i] > 0]
            fwd_deg = sum(site_deg[i] for i in eligible)

        # Pick uniformly over all fwd_deg valid single-site neighbor moves
        r = rng.randrange(fwd_deg)
        chosen_site = eligible[-1]
        for idx in eligible:
            d = site_deg[idx]
            if r < d:
                chosen_site = idx
                break
            r -= d

        cur_aa = state[chosen_site]
        choices = [aa for aa in alphabets[chosen_site] if aa != cur_aa]
        new_aa = choices[r % len(choices)]
        new_state = state[:chosen_site] + (new_aa,) + state[chosen_site + 1:]

        was_wt = cur_aa == wt_state[chosen_site]
        now_wt = new_aa == wt_state[chosen_site]
        new_n_mut = n_mut + (1 if (was_wt and not now_wt) else (-1 if (not was_wt and now_wt) else 0))
        rev_deg = _neighbor_count(new_state, new_n_mut)
        return new_state, new_n_mut, fwd_deg, rev_deg

    base_wt_record: Dict[str, float] = (
        dict(wt_record)
        if wt_record is not None
        else {
            "wt_lora_pred": 0.0,
            "mt_lora_pred": 0.0,
            "combined_pred": 0.0,
            "epi_pred": 0.0,
        }
    )
    eval_cache: Dict[Tuple[str, ...], Dict[str, float]] = {}
    if initial_cache:
        for st, rec in initial_cache.items():
            eval_cache[tuple(st)] = dict(rec)
    eval_cache[wt_state] = dict(base_wt_record)

    visit_counts: Dict[Tuple[str, ...], int] = {}
    first_seen_step: Dict[Tuple[str, ...], int] = {}
    model_evals = 0
    cache_hits = 0

    # Initialize parallel chains: Chain 0 starts at WT; remaining chains start at diverse random
    # valid states (1..min(2, m_max) mutations) so multi-start chains explore distinct basins.
    cur_states: List[Tuple[str, ...]] = [wt_state]
    cur_n_muts: List[int] = [0]
    mutable_indices = [i for i in range(k) if len(sites[i].mut_aas) > 0]
    for _c in range(1, n_chains):
        init_m = rng.randint(1, min(2, m_max, len(mutable_indices)))
        chosen_pos = rng.sample(mutable_indices, init_m)
        st_list = list(wt_state)
        for p_idx in chosen_pos:
            st_list[p_idx] = rng.choice(sites[p_idx].mut_aas)
        st_tup = tuple(st_list)
        cur_states.append(st_tup)
        cur_n_muts.append(init_m)

    init_to_eval: List[Tuple[str, ...]] = []
    seen_init: Set[Tuple[str, ...]] = set()
    for st in cur_states:
        if st != wt_state and st not in eval_cache and st not in seen_init:
            seen_init.add(st)
            init_to_eval.append(st)
    if init_to_eval:
        init_scores = score_batch_fn(init_to_eval)
        if len(init_scores) != len(init_to_eval):
            raise RuntimeError(
                f"score_batch_fn returned {len(init_scores)} results for {len(init_to_eval)} initial states."
            )
        for st, rec in zip(init_to_eval, init_scores):
            eval_cache[st] = dict(rec)
            first_seen_step.setdefault(st, 0)
        model_evals += len(init_to_eval)

    best_state: Optional[Tuple[str, ...]] = None
    best_energy = float("-inf")
    for st in cur_states:
        if st != wt_state:
            visit_counts[st] = visit_counts.get(st, 0) + 1
            first_seen_step.setdefault(st, 0)
            en = _extract_energy(eval_cache[st], score_key)
            if np.isfinite(en) and en > best_energy:
                best_energy = en
                best_state = st

    total_proposals = 0
    total_accepted = 0

    for step in range(1, steps + 1):
        proposals: List[Tuple[Tuple[str, ...], int, int, int]] = []
        unique_uncached: List[Tuple[str, ...]] = []
        seen_uncached: Set[Tuple[str, ...]] = set()

        for c in range(n_chains):
            prop = _propose_neighbor(cur_states[c], cur_n_muts[c])
            proposals.append(prop)
            pst = prop[0]
            if pst in eval_cache:
                cache_hits += 1
            elif pst not in seen_uncached:
                seen_uncached.add(pst)
                unique_uncached.append(pst)
            else:
                # Duplicate uncached proposal within the same step — scored once in the batch
                cache_hits += 1

        if unique_uncached:
            batch_scores = score_batch_fn(unique_uncached)
            if len(batch_scores) != len(unique_uncached):
                raise RuntimeError(
                    f"score_batch_fn returned {len(batch_scores)} results for {len(unique_uncached)} proposed states."
                )
            for pst, rec in zip(unique_uncached, batch_scores):
                eval_cache[pst] = dict(rec)
                first_seen_step.setdefault(pst, step)
            model_evals += len(unique_uncached)

        for c in range(n_chains):
            prop_state, prop_n_mut, fwd_deg, rev_deg = proposals[c]
            e_cur = _extract_energy(eval_cache[cur_states[c]], score_key)
            e_prop = _extract_energy(eval_cache[prop_state], score_key)
            total_proposals += 1

            if prop_state != wt_state and np.isfinite(e_prop) and e_prop > best_energy:
                best_energy = e_prop
                best_state = prop_state

            accept = False
            if np.isfinite(e_prop):
                if not np.isfinite(e_cur):
                    accept = True
                else:
                    delta = e_prop - e_cur
                    if temperature <= 0.0:
                        accept = delta > 0.0
                    else:
                        log_hastings = math.log(fwd_deg / rev_deg) if fwd_deg != rev_deg else 0.0
                        log_alpha = log_hastings + (delta / temperature)
                        if log_alpha >= 0.0:
                            accept = True
                        else:
                            u = rng.random()
                            accept = (u > 0.0) and (math.log(u) < log_alpha)

            if accept:
                cur_states[c] = prop_state
                cur_n_muts[c] = prop_n_mut
                total_accepted += 1

            st_now = cur_states[c]
            if st_now != wt_state:
                visit_counts[st_now] = visit_counts.get(st_now, 0) + 1
                first_seen_step.setdefault(st_now, step)

        if progress_cb is not None:
            acc_rate = total_accepted / max(1, total_proposals)
            n_uniq_non_wt = max(0, len(eval_cache) - 1)
            progress_cb(step, steps, best_energy, n_uniq_non_wt, acc_rate)

    non_wt_records = {st: rec for st, rec in eval_cache.items() if st != wt_state}
    return {
        "records": non_wt_records,
        "visit_counts": visit_counts,
        "first_seen_step": first_seen_step,
        "best_state": best_state,
        "best_energy": best_energy if np.isfinite(best_energy) else float("nan"),
        "total_proposals": total_proposals,
        "total_accepted": total_accepted,
        "acceptance_rate": total_accepted / max(1, total_proposals),
        "cache_hits": cache_hits,
        "model_evals": model_evals,
        "n_unique_non_wt": len(non_wt_records),
    }


def _min_pairwise_dist(seq_positions: Sequence[int], dist_matrix: Optional[np.ndarray]) -> float:
    """Return min pairwise heavy-atom distance (A) across >= 2 1-based sequence indices."""
    if dist_matrix is None or len(seq_positions) < 2:
        return float("nan")
    best = float("inf")
    n = len(seq_positions)
    for a in range(n):
        ia = seq_positions[a] - 1
        for b in range(a + 1, n):
            ib = seq_positions[b] - 1
            d = float(dist_matrix[ia, ib])
            if np.isfinite(d) and d < best:
                best = d
    return best if np.isfinite(best) else float("nan")


def build_combinatorial_output_df(
    sites: Sequence[SiteSpec],
    state_records: Dict[Tuple[str, ...], Dict[str, float]],
    *,
    pdb_file: str,
    code: str,
    chain: str,
    dist_matrix: Optional[np.ndarray] = None,
    visit_counts: Optional[Dict[Tuple[str, ...], int]] = None,
    first_seen_step: Optional[Dict[Tuple[str, ...], int]] = None,
    extra_wt_singles: Optional[Dict[Tuple[str, ...], float]] = None,
    rank_col_prefer: str = "combined_pred",
    backbone_mut_tuples: Optional[Sequence[Tuple[str, int, str]]] = None,
    seq_to_pdb: Optional[Dict[int, str]] = None,
    backbone_mutation: Optional[str] = None,
    backbone_ref: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble the Tab-2-compatible unified output DataFrame and ranked multi-mutant summary.

    Singles (``n_mut == 1``, or unvisited cached-WT ``|B|+1`` rows in ``wt`` compound mode)
    appear first, followed by evaluated multi-mutants ranked descending by ``combined_pred``
    (falling back to ``wt_lora_pred`` under ``--skip_reverse``) with 1-based ``full_rank``.
    """
    wt_state = tuple(s.wt_aa for s in sites)
    rows: List[Dict[str, Any]] = []
    seen_states: Set[Tuple[str, ...]] = set()
    is_wt_compound = bool(backbone_ref == "wt" and backbone_mut_tuples)
    bb_tups = tuple(backbone_mut_tuples or ())
    pdb_map = dict(seq_to_pdb or {})
    for s in sites:
        pdb_map.setdefault(s.seq_pos, s.pdb_label)

    def _make_row(state: Tuple[str, ...], rec: Dict[str, float], *, is_extra_wt_single: bool = False) -> Dict[str, Any]:
        muts, renum_s, pdb_s = state_to_mutations(sites, state)
        if is_wt_compound:
            merged = sorted(list(bb_tups) + list(muts), key=lambda t: int(t[1]))
            muts = tuple(merged)
            renum_s = ":".join(f"{w}{p}{m}" for w, p, m in merged)
            pdb_s = ":".join(f"{w}{pdb_map[p]}{m}" for w, p, m in merged)
        n_mut = len(muts)
        d_val = _min_pairwise_dist([m[1] for m in muts], dist_matrix) if n_mut >= 2 else float("nan")
        wt_p = rec.get("wt_lora_pred", float("nan"))
        mt_p = rec.get("mt_lora_pred", float("nan"))
        comb_p = rec.get("combined_pred", float("nan"))
        epi_p = rec.get("epi_pred", float("nan"))
        if n_mut == 1 and (epi_p is None or not np.isfinite(epi_p)):
            epi_p = 0.0
        row: Dict[str, Any] = {
            "pdb_file": pdb_file,
            "code": code,
            "chain": str(chain),
            "mut_type_renumbered": renum_s,
            "mut_type_pdb": pdb_s,
            "n_mut": int(n_mut),
            "wt_lora_pred": float(wt_p) if wt_p is not None else float("nan"),
            "mt_lora_pred": float(mt_p) if mt_p is not None else float("nan"),
            "combined_pred": float(comb_p) if comb_p is not None else float("nan"),
            "epi_pred": float(epi_p) if epi_p is not None else float("nan"),
            "dist": d_val,
            "full_rank": pd.NA,
            "_is_extra_wt_single": bool(is_extra_wt_single),
        }
        if visit_counts is not None:
            row["mcmc_visits"] = int(visit_counts.get(state, 0))
        if first_seen_step is not None:
            fs = first_seen_step.get(state)
            row["mcmc_first_step"] = int(fs) if fs is not None else pd.NA
        return row

    for st, rec in state_records.items():
        if st == wt_state:
            continue
        seen_states.add(st)
        rows.append(_make_row(st, rec, is_extra_wt_single=False))

    if extra_wt_singles:
        for st, wt_sc in extra_wt_singles.items():
            if st == wt_state or st in seen_states:
                continue
            seen_states.add(st)
            rows.append(
                _make_row(
                    st,
                    {
                        "wt_lora_pred": float(wt_sc),
                        "mt_lora_pred": float("nan"),
                        "combined_pred": float("nan"),
                        "epi_pred": float("nan") if is_wt_compound else 0.0,
                    },
                    is_extra_wt_single=True,
                )
            )

    if not rows:
        cols = [
            c for c in _OUTPUT_COL_ORDER
            if (visit_counts is not None or c not in ("mcmc_visits", "mcmc_first_step"))
            and (backbone_mutation or c not in ("backbone_mutation", "backbone_ref"))
        ]
        empty = pd.DataFrame(columns=cols)
        return empty, empty

    df = pd.DataFrame(rows)
    if is_wt_compound:
        singles_df = df[df["_is_extra_wt_single"]].drop(columns=["_is_extra_wt_single"]).copy()
        multis_df = df[~df["_is_extra_wt_single"]].drop(columns=["_is_extra_wt_single"]).copy()
    else:
        df = df.drop(columns=["_is_extra_wt_single"])
        singles_df = df[df["n_mut"] == 1].copy()
        multis_df = df[df["n_mut"] >= 2].copy()

    def _pick_rank_col(sub: pd.DataFrame) -> str:
        if rank_col_prefer in sub.columns and pd.to_numeric(sub[rank_col_prefer], errors="coerce").notna().any():
            return rank_col_prefer
        if "combined_pred" in sub.columns and pd.to_numeric(sub["combined_pred"], errors="coerce").notna().any():
            return "combined_pred"
        return "wt_lora_pred"

    if not singles_df.empty:
        s_rcol = _pick_rank_col(singles_df)
        singles_df["_sort"] = pd.to_numeric(singles_df[s_rcol], errors="coerce")
        singles_df = singles_df.sort_values(
            by=["_sort", "mut_type_pdb"], ascending=[False, True], na_position="last", kind="mergesort"
        ).drop(columns=["_sort"]).reset_index(drop=True)

    if not multis_df.empty:
        m_rcol = _pick_rank_col(multis_df)
        multis_df["_sort"] = pd.to_numeric(multis_df[m_rcol], errors="coerce")
        multis_df = multis_df.sort_values(
            by=["_sort", "mut_type_pdb"], ascending=[False, True], na_position="last", kind="mergesort"
        ).drop(columns=["_sort"]).reset_index(drop=True)
        multis_df["full_rank"] = np.arange(1, len(multis_df) + 1, dtype=np.int64)
        ranked_summary = multis_df
    else:
        if not singles_df.empty:
            singles_df["full_rank"] = np.arange(1, len(singles_df) + 1, dtype=np.int64)
        ranked_summary = singles_df

    unified = pd.concat([singles_df, multis_df], ignore_index=True, sort=False)
    # Match inference.py convention: drop score/epistasis columns that are entirely NaN (e.g. --skip_reverse)
    for opt_col in ("mt_lora_pred", "combined_pred", "epi_pred"):
        if opt_col in unified.columns and pd.to_numeric(unified[opt_col], errors="coerce").isna().all():
            unified = unified.drop(columns=[opt_col])
    if "combined_pred" not in unified.columns and "epi_pred" in unified.columns:
        # Avoid 0.0-only singles epi_pred masking WT-only multi-mutants in parsers
        unified = unified.drop(columns=["epi_pred"])
    if backbone_mutation:
        unified["backbone_mutation"] = str(backbone_mutation)
        unified["backbone_ref"] = str(backbone_ref or "background")
    ordered = [c for c in _OUTPUT_COL_ORDER if c in unified.columns]
    extras = [c for c in unified.columns if c not in ordered]
    unified = unified[ordered + extras]
    return unified, ranked_summary


def _print_top_summary(ranked_df: pd.DataFrame, strategy: str, max_rows: int = 10) -> None:
    if ranked_df.empty:
        _safe_print("[Summary] No combinatorial variants produced.")
        return
    lbl = "MCMC" if strategy == "mcmc" else "Deterministic"
    _safe_print(f"\n[Summary] Top {min(max_rows, len(ranked_df))} Combinatorial Variants ({lbl}):")
    top_rows = ranked_df.head(max_rows)
    mut_w = max(16, min(64, max((len(str(m)) for m in top_rows["mut_type_pdb"].tolist()), default=16)))
    has_visits = "mcmc_visits" in top_rows.columns
    header = (
        f"{'Rank':>4}  {'Mutation':<{mut_w}}  {'k':>2}  {'Comb ΔΔG':>9}  {'WT ΔΔG':>9}  "
        f"{'Epistasis':>9}  {'Dist(Å)':>7}"
        + (f"  {'Visits':>6}" if has_visits else "")
    )
    _safe_print(header)
    _safe_print("-" * len(header))
    for row in top_rows.itertuples(index=False):
        r = getattr(row, "full_rank", "")
        mut = getattr(row, "mut_type_pdb", "")
        k_val = getattr(row, "n_mut", "")
        comb = getattr(row, "combined_pred", np.nan)
        wt_p = getattr(row, "wt_lora_pred", np.nan)
        epi = getattr(row, "epi_pred", np.nan)
        dist = getattr(row, "dist", np.nan)
        comb_s = f"{comb:+9.3f}" if pd.notna(comb) else f"{'N/A':>9}"
        wt_s = f"{wt_p:+9.3f}" if pd.notna(wt_p) else f"{'N/A':>9}"
        epi_s = f"{epi:+9.3f}" if pd.notna(epi) else f"{'N/A':>9}"
        dist_s = f"{dist:7.2f}" if pd.notna(dist) else f"{'N/A':>7}"
        line = f"{r:>4}  {mut:<{mut_w}}  {k_val:>2}  {comb_s}  {wt_s}  {epi_s}  {dist_s}"
        if has_visits:
            vis = getattr(row, "mcmc_visits", 0)
            line += f"  {int(vis) if pd.notna(vis) else 0:>6d}"
        _safe_print(line)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Combinatorial Mutational Screen runner for ESM-MSR (Deterministic & MCMC)."
    )
    p.add_argument("--repo_dir", type=str, required=True, help="Path to esm-msr repository root.")
    p.add_argument("--pdb_file", type=str, required=True, help="Path to input PDB or mmCIF structure.")
    p.add_argument("--code", type=str, default="protein", help="Protein code identifier.")
    p.add_argument("--chain", type=str, default="A", help="Target chain ID.")
    p.add_argument("--output_csv", type=str, required=True, help="Path to unified output CSV.")
    p.add_argument(
        "--positions",
        type=str,
        required=True,
        help="Required comma-separated PDB residue positions for combinatorial screening (e.g. 12,15,28 or -2,15A).",
    )
    p.add_argument(
        "--strategy",
        type=str,
        default="deterministic",
        choices=["deterministic", "mcmc"],
        help="Search strategy: 'deterministic' (exhaustive up to --max_mutations) or 'mcmc' (batched Metropolis-Hastings).",
    )
    p.add_argument(
        "--max_mutations",
        type=int,
        default=None,
        help="Optional max simultaneous mutations per variant (1..len(positions)); omit to allow all positions to mutate.",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="MCMC temperature T in kcal/mol (higher = more exploration; 0.0 = strict greedy hill climbing).",
    )
    p.add_argument("--mcmc_steps", type=int, default=200, help="Number of MCMC steps per chain (default: 200).")
    p.add_argument("--mcmc_chains", type=int, default=8, help="Number of parallel MCMC chains scored in batches (default: 8).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for MCMC sampling (default: 42).")
    p.add_argument(
        "--backbone",
        type=str,
        default=None,
        choices=["esm3_sm_open_v0", "esmc_600m", "esmc_300m", "esmc_6b"],
        help="Pretrained base model backbone. Default: checkpoint hparams.",
    )
    p.add_argument("--zero_shot", action="store_true", help="Canonical zero-shot preset (independent masking, calibration disabled).")
    p.add_argument("--checkpoint_path", type=str, default=None, help="Path to LoRA checkpoint (.safetensors/.pt/.ckpt) or hf:// URI.")
    p.add_argument("--lora_config", type=str, default=None, help="Optional path to lora_config JSON.")
    p.add_argument("--hparams_path", type=str, default=None, help="Optional path to hparams.yaml.")
    p.add_argument("--base_model_loc", type=str, default=None, help="Optional local base weights directory.")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (cuda, cuda:0, mps, cpu).")
    p.add_argument("--model_dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--batch_size", type=int, default=16, help="Inference batch size.")
    p.add_argument("--sigma", type=float, default=1.0, help="Tied multiplier for both WT and MT LoRA alpha.")
    p.add_argument("--lora_alpha_wt", type=float, default=None, help="Direct override for WT LoRA alpha.")
    p.add_argument("--lora_alpha_mt", type=float, default=None, help="Direct override for MT LoRA alpha.")
    p.add_argument("--mask_strategy", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--mask_strategy_wt", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--mask_strategy_mt", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--plddt_mode", type=str, default=None, choices=["zero", "one", "infer"])
    p.add_argument("--disable_calibration", action="store_true", help="Bypass WT/MT affine calibration heads.")
    p.add_argument("--cal_scale_wt", type=float, default=None, help="Optional manual WT calibration scale (> 0).")
    p.add_argument("--cal_bias_wt", type=float, default=None, help="Optional manual WT calibration bias.")
    p.add_argument("--cal_scale_mt", type=float, default=None, help="Optional manual MT calibration scale (> 0).")
    p.add_argument("--cal_bias_mt", type=float, default=None, help="Optional manual MT calibration bias.")
    p.add_argument("--skip_reverse", action="store_true", help="Skip MT pass (WT-view additive approximation only).")
    p.add_argument("--skip_fix_noncanonical", action="store_true", help="Skip PDBFixer non-canonical residue replacement.")
    p.add_argument("--exclude_wt_cys", action="store_true", help="Exclude WT Cysteine positions.")
    p.add_argument("--exclude_wt_pro", action="store_true", help="Exclude WT Proline positions.")
    p.add_argument("--exclude_mut_cys", action="store_true", help="Exclude mutations to Cysteine.")
    p.add_argument("--exclude_mut_pro", action="store_true", help="Exclude mutations to Proline.")
    p.add_argument(
        "--backbone_mutation",
        type=str,
        default=None,
        help="Optional PDB-numbered fixed backbone mutation(s) (e.g. A12C:D15E).",
    )
    p.add_argument(
        "--backbone_ref",
        type=str,
        default="background",
        choices=["background", "wt"],
        help="Backbone mutation reference frame: 'background' (mutated bg ΔΔG | B) or 'wt' (original WT compound B+M).",
    )
    return p


def _load_model_and_scorer(
    args: argparse.Namespace,
    stage_pdb: str,
    stage_chain: str,
    repo_src: str,
    *,
    model_provider: Optional[Callable[[argparse.Namespace], Tuple[Any, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Load MSRModel, preprocess structure, compute WT cache + distance matrix, and build batch scorer."""
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)

    import torch
    from esm.utils.structure.protein_chain import ProteinChain
    from esm_msr.config import DEFAULT_BACKBONE, is_esmc_backbone, resolve_backbone
    from esm_msr.downloads import resolve_checkpoint_spec
    from esm_msr.inference import (
        _dtype_autocast,
        _prepare_sparse_batch,
        apply_lora_alpha_overrides,
        build_zeroshot_lora_config,
        calibration_from_hparams,
        configure_base_model_location,
        parse_hparams_to_lora_config,
        plddt_mode_from_hparams,
        preprocess_structure,
        resolve_calibration,
        resolve_effective_mask_strategy,
        resolve_plddt_mode,
        warn_sigma_zero_settings,
    )
    from esm_msr.models import MSRModel
    from esm_msr.preprocess import compute_pairwise_heavy_atom_dist_matrix, get_pdb_to_seq_mapping

    provider_info: Dict[str, Any] = {}
    if model_provider is not None:
        model, provider_info = model_provider(args)
        device = torch.device(provider_info["device"])
        eff_mask_strategy = provider_info["eff_mask_strategy"]
    else:
        ckpt_path = args.checkpoint_path
        if ckpt_path and str(ckpt_path).strip().lower().startswith("hf://"):
            ckpt_path = resolve_checkpoint_spec(ckpt_path)
        elif ckpt_path:
            ckpt_path = os.path.abspath(os.path.expanduser(ckpt_path))

        eff_sigma = 0.0 if args.zero_shot else float(args.sigma)
        lora_config = None
        adapter_mode = "dual"
        lora_mode = "ensemble"
        checkpoint_cal = None
        ckpt_mask_strategy = None
        native_cond_for_mt = False
        mask_native_cond_struct = False
        fused_antisymmetric = False
        ckpt_plddt_mode = "one" if args.zero_shot else "zero"
        ckpt_sequence_only = False
        ckpt_disable_calibration = bool(args.zero_shot)
        ckpt_backbone = DEFAULT_BACKBONE
        ckpt_residual_mt_lora = False
        ckpt_mlp_head = False
        ckpt_mlp_hidden_dim = 512
        ckpt_mlp_raw_output = False
        ckpt_mlp_antisym_diff = False
        ckpt_freeze_backbone = False

        if args.lora_config:
            cfg_path = os.path.abspath(os.path.expanduser(args.lora_config))
            with open(cfg_path, "r", encoding="utf-8") as fh:
                lora_config = json.load(fh)
            adapter_mode = lora_config.get("adapter_mode", "dual")
            lora_mode = lora_config.get("lora_mode", "ensemble")
            checkpoint_cal = calibration_from_hparams(lora_config)
            ckpt_mask_strategy = lora_config.get("mask_strategy")
            native_cond_for_mt = bool(lora_config.get("native_cond_for_mt", False))
            mask_native_cond_struct = bool(lora_config.get("mask_native_cond_struct", False))
            fused_antisymmetric = bool(lora_config.get("fused_antisymmetric", False))
            ckpt_plddt_mode = "one" if args.zero_shot else plddt_mode_from_hparams(lora_config)
            ckpt_sequence_only = bool(lora_config.get("sequence_only", False))
            ckpt_disable_calibration = bool(args.zero_shot) or bool(lora_config.get("disable_calibration", False))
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
                lora_alpha_wt=0.0 if args.zero_shot else args.lora_alpha_wt,
                lora_alpha_mt=0.0 if args.zero_shot else args.lora_alpha_mt,
            )
        else:
            hp_path = os.path.abspath(os.path.expanduser(args.hparams_path)) if args.hparams_path else None
            if not hp_path and ckpt_path:
                sib = os.path.join(os.path.dirname(ckpt_path), "hparams.yaml")
                if os.path.isfile(sib):
                    hp_path = sib
            if hp_path:
                parsed_cfg = parse_hparams_to_lora_config(
                    hp_path,
                    sigma=eff_sigma,
                    lora_alpha_wt=0.0 if args.zero_shot else args.lora_alpha_wt,
                    lora_alpha_mt=0.0 if args.zero_shot else args.lora_alpha_mt,
                )
                adapter_mode = parsed_cfg.get("adapter_mode", "dual")
                lora_mode = parsed_cfg.get("lora_mode", "ensemble")
                checkpoint_cal = parsed_cfg.get("calibration")
                ckpt_mask_strategy = parsed_cfg.get("mask_strategy")
                native_cond_for_mt = bool(parsed_cfg.get("native_cond_for_mt", False))
                mask_native_cond_struct = bool(parsed_cfg.get("mask_native_cond_struct", False))
                fused_antisymmetric = bool(parsed_cfg.get("fused_antisymmetric", False))
                ckpt_plddt_mode = "one" if args.zero_shot else plddt_mode_from_hparams(parsed_cfg)
                ckpt_sequence_only = bool(parsed_cfg.get("sequence_only", False))
                ckpt_disable_calibration = bool(args.zero_shot) or bool(parsed_cfg.get("disable_calibration", False))
                ckpt_backbone = resolve_backbone(parsed_cfg.get("backbone", DEFAULT_BACKBONE))
                ckpt_residual_mt_lora = bool(parsed_cfg.get("residual_mt_lora", False))
                ckpt_mlp_head = bool(parsed_cfg.get("mlp_head", False))
                ckpt_mlp_hidden_dim = int(parsed_cfg.get("mlp_hidden_dim", 512))
                ckpt_mlp_raw_output = bool(parsed_cfg.get("mlp_raw_output", False))
                ckpt_mlp_antisym_diff = bool(parsed_cfg.get("mlp_antisym_diff", False))
                ckpt_freeze_backbone = bool(parsed_cfg.get("freeze_backbone", False))
                lora_config = {"wt_config": parsed_cfg["wt_config"], "mt_config": parsed_cfg["mt_config"]}
            elif not ckpt_path and (
                args.zero_shot
                or eff_sigma == 0.0
                or (
                    args.lora_alpha_wt is not None and float(args.lora_alpha_wt) == 0.0
                    and args.lora_alpha_mt is not None and float(args.lora_alpha_mt) == 0.0
                )
            ):
                lora_config = build_zeroshot_lora_config()
            else:
                raise RuntimeError(
                    "Provide --checkpoint_path (with sibling hparams.yaml), --hparams_path/--lora_config, or --zero_shot."
                )

        eff_plddt_mode = resolve_plddt_mode(plddt_mode=args.plddt_mode) if args.plddt_mode is not None else ckpt_plddt_mode
        eff_backbone = resolve_backbone(args.backbone if args.backbone is not None else ckpt_backbone)
        if ckpt_path is not None and args.backbone is not None and eff_backbone != ckpt_backbone:
            raise RuntimeError(
                f"Requested --backbone '{eff_backbone}' does not match checkpoint hparams backbone '{ckpt_backbone}'."
            )
        eff_sequence_only = ckpt_sequence_only or is_esmc_backbone(eff_backbone)
        eff_disable_calibration = bool(args.disable_calibration) or ckpt_disable_calibration
        eff_mask_strategy = resolve_effective_mask_strategy(
            ckpt_mask_strategy,
            mask_strategy=args.mask_strategy,
            mask_strategy_wt=args.mask_strategy_wt,
            mask_strategy_mt=args.mask_strategy_mt,
            zero_shot=bool(args.zero_shot),
        )

        dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
        model_dtype = dtype_map[args.model_dtype]
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested --device '{args.device}', but CUDA is not available in this Python environment."
            )
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested --device 'mps', but Apple Metal (MPS) is not available.")
        if device.type == "cpu" and (
            model_dtype == torch.float16
            or (model_dtype == torch.bfloat16 and not is_esmc_backbone(eff_backbone))
        ):
            raise RuntimeError(
                f"--model_dtype '{args.model_dtype}' is not supported for {eff_backbone} on CPU. Use --model_dtype float32."
            )

        cal = resolve_calibration(checkpoint_cal, None, None)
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

        _safe_print(
            f"[Combinatorial] Loading {eff_backbone} on {device} (dtype={args.model_dtype}, "
            f"view={'WT-only' if args.skip_reverse else 'Dual-view'})..."
        )
        saved_path = configure_base_model_location(args.base_model_loc, backbone=eff_backbone)
        try:
            model = MSRModel(
                lora_config=lora_config,
                shared_scale_init=1,
                shared_bias_init=0,
                inference_mode=True,
                plddt_mode=eff_plddt_mode,
                sequence_only=eff_sequence_only,
                model_dtype=model_dtype,
                adapter_mode=adapter_mode,
                lora_mode=lora_mode,
                tie_mt_scale=cal["tie_mt_scale"],
                per_mutation_bias=cal["per_mutation_bias"],
                native_cond_mt_input=native_cond_for_mt,
                mask_native_cond_struct=mask_native_cond_struct,
                fused_antisymmetric=fused_antisymmetric,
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
            if saved_path is not None:
                os.chdir(saved_path)

        if ckpt_path is not None:
            model.load_lora_weights(checkpoint_path=ckpt_path)

        model.apply_calibration_overrides(
            scale_wt=args.cal_scale_wt,
            bias_wt=args.cal_bias_wt,
            scale_mt=args.cal_scale_mt,
            bias_mt=args.cal_bias_mt,
        )
        model.to(device)
        model.eval()

    # Load chain & residue mapping + encoded structure inputs once
    chain_obj = ProteinChain.from_pdb(stage_pdb, stage_chain)
    wt_seq_chain = chain_obj.sequence
    seq_to_pdb, pdb_to_seq = get_pdb_to_seq_mapping(stage_pdb, stage_chain, wt_seq_chain, chain_obj=chain_obj)

    resolved_bb = None
    bb_ref = str(getattr(args, "backbone_ref", "background") or "background").strip().lower()
    if getattr(args, "backbone_mutation", None):
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        if cur_dir not in sys.path:
            sys.path.insert(0, cur_dir)
        from backbone_screen import resolve_backbone_mutations

        resolved_bb = resolve_backbone_mutations(
            args.backbone_mutation, wt_seq_chain, seq_to_pdb, pdb_to_seq, chain=args.chain
        )

    bb_seq_for_preprocess = resolved_bb.seq_str if (resolved_bb is not None and bb_ref == "background") else None
    is_native_cond = bool(bb_seq_for_preprocess)
    preprocess_fn = provider_info.get("preprocess_structure_fn") or preprocess_structure
    seq_toks, coords, plddt, struct_toks, wt_seq_str = preprocess_fn(
        model,
        stage_pdb,
        stage_chain,
        device,
        backbone_mutation=bb_seq_for_preprocess,
        assert_wt=True,
        mask_struct_only=bool(is_native_cond and getattr(model, "mask_native_cond_struct", False)),
    )
    coords_unpadded, _, _ = chain_obj.to_structure_encoder_inputs()
    dist_matrix_t = compute_pairwise_heavy_atom_dist_matrix(coords_unpadded)
    dist_matrix = dist_matrix_t.detach().cpu().numpy()

    cached_wt_esm3 = None
    wt_mask_strat = eff_mask_strategy.get("wt") if isinstance(eff_mask_strategy, dict) else eff_mask_strategy
    if wt_mask_strat is None:
        wt_out_fn = provider_info.get("get_wt_output_fn")
        with torch.no_grad(), _dtype_autocast(model, device):
            if wt_out_fn is not None:
                out = wt_out_fn(model, seq_toks, coords, struct_toks, plddt)
            else:
                out = model._get_esm3_outputs(seq_toks, coords, struct_toks, plddt)
        cached_wt_esm3 = {
            "seq": seq_toks,
            "logits": model._logits_from_esm3_output(out, "wt"),
            "embeddings": getattr(out, "embeddings", None),
        }

    def _score_mut_tuples(
        muts_list: Sequence[Tuple[Tuple[str, int, str], ...]],
        *,
        skip_reverse: bool,
        quiet: bool = True,
    ) -> List[Dict[str, float]]:
        if not muts_list:
            return []
        sparse = _prepare_sparse_batch(model, list(muts_list), device)
        with torch.no_grad(), _dtype_autocast(model, device):
            out = model.score_screening_batch(
                wt_sequence_tokens=seq_toks,
                mut_pos=sparse["mut_pos"],
                wt_id=sparse["wt_id"],
                mt_id=sparse["mt_id"],
                mut_mask=sparse["mut_mask"],
                coords=coords,
                structure_tokens=struct_toks,
                plddt=plddt,
                mask_strategy=eff_mask_strategy,
                batch_size=args.batch_size,
                skip_reverse=skip_reverse,
                cached_wt_esm3=cached_wt_esm3,
                quiet=quiet,
                is_native_cond=is_native_cond,
            )
        wt_arr = out["wt_lora_pred"].detach().float().cpu().numpy()
        mt_arr = out["mt_lora_pred"].detach().float().cpu().numpy()
        comb_arr = out["combined_pred"].detach().float().cpu().numpy()
        results: List[Dict[str, float]] = []
        for i, muts in enumerate(muts_list):
            w_v = float(wt_arr[i])
            m_v = float(mt_arr[i])
            c_v = float(comb_arr[i])
            epi_v = 0.0 if len(muts) == 1 else (c_v - w_v if (np.isfinite(c_v) and np.isfinite(w_v)) else float("nan"))
            results.append(
                {
                    "wt_lora_pred": w_v,
                    "mt_lora_pred": m_v,
                    "combined_pred": c_v,
                    "epi_pred": epi_v,
                }
            )
        return results

    return {
        "wt_seq": wt_seq_str,
        "seq_to_pdb": seq_to_pdb,
        "pdb_to_seq": pdb_to_seq,
        "dist_matrix": dist_matrix,
        "has_wt_cache": cached_wt_esm3 is not None,
        "score_mut_tuples": _score_mut_tuples,
        "resolved_bb": resolved_bb,
    }


def _prepare_stage_structure(
    pdb_abs: str,
    chain: str,
    work_dir: str,
    repo_src: str,
    skip_fix_noncanonical: bool,
) -> Tuple[str, str]:
    """Copy PDB/mmCIF into work_dir, remap multi-char mmCIF chains if needed, and optionally fix non-canonical residues."""
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    from esm_msr.preprocess import convert_mmcif_to_pdb, fix_noncanonical_residues, is_mmcif_path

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

    return stage_pdb, stage_chain


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    model_provider: Optional[Callable[[argparse.Namespace], Tuple[Any, Dict[str, Any]]]] = None,
    prepare_pdb_fn: Optional[Callable[[str, str, bool], Tuple[str, str]]] = None,
) -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        pos_tokens = parse_positions_spec(args.positions)
    except ValueError as e:
        parser.error(str(e))
    if not pos_tokens:
        parser.error("--positions must specify at least one PDB residue position.")

    if args.max_mutations is not None and args.max_mutations < 1:
        parser.error("--max_mutations must be >= 1.")
    if args.temperature < 0.0:
        parser.error("--temperature must be >= 0.0.")
    if args.mcmc_steps < 1:
        parser.error("--mcmc_steps must be >= 1.")
    if args.mcmc_chains < 1:
        parser.error("--mcmc_chains must be >= 1.")
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1.")

    has_manual_cal = any(
        v is not None for v in (args.cal_scale_wt, args.cal_bias_wt, args.cal_scale_mt, args.cal_bias_mt)
    )
    if args.zero_shot and args.checkpoint_path:
        parser.error("--zero_shot cannot be combined with --checkpoint_path.")
    if (args.zero_shot or args.disable_calibration) and has_manual_cal:
        parser.error("Manual calibration overrides (--cal_*) cannot be combined with --zero_shot or --disable_calibration.")
    if args.zero_shot and (
        (args.lora_alpha_wt is not None and float(args.lora_alpha_wt) != 0.0)
        or (args.lora_alpha_mt is not None and float(args.lora_alpha_mt) != 0.0)
    ):
        parser.error("--zero_shot requires zero LoRA alpha.")
    is_zero_alpha = (
        args.zero_shot
        or float(args.sigma) == 0.0
        or (
            args.lora_alpha_wt is not None and float(args.lora_alpha_wt) == 0.0
            and args.lora_alpha_mt is not None and float(args.lora_alpha_mt) == 0.0
        )
    )
    if not args.checkpoint_path and not args.hparams_path and not args.lora_config and not is_zero_alpha:
        parser.error("Provide --checkpoint_path, --hparams_path/--lora_config, or --zero_shot.")

    repo_dir = os.path.abspath(os.path.expanduser(args.repo_dir))
    repo_src = os.path.join(repo_dir, "src")
    if not os.path.isfile(os.path.join(repo_src, "esm_msr", "inference.py")):
        raise FileNotFoundError(f"Could not locate esm_msr/inference.py under '{repo_dir}'.")

    pdb_abs = os.path.abspath(os.path.expanduser(args.pdb_file))
    if not os.path.isfile(pdb_abs):
        raise FileNotFoundError(f"Input structure file not found: '{pdb_abs}'.")

    output_csv = os.path.abspath(os.path.expanduser(args.output_csv))
    output_dir = os.path.dirname(output_csv) or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    t_total = time.perf_counter()
    work_dir = tempfile.mkdtemp(prefix="esm_msr_combinatorial_")
    try:
        if prepare_pdb_fn is not None:
            stage_pdb, stage_chain = prepare_pdb_fn(pdb_abs, args.chain, bool(args.skip_fix_noncanonical))
        else:
            stage_pdb, stage_chain = _prepare_stage_structure(
                pdb_abs, args.chain, work_dir, repo_src, args.skip_fix_noncanonical
            )
        ctx = _load_model_and_scorer(args, stage_pdb, stage_chain, repo_src, model_provider=model_provider)
        wt_seq: str = ctx["wt_seq"]
        seq_to_pdb: Dict[int, str] = ctx["seq_to_pdb"]
        pdb_to_seq: Dict[str, int] = ctx["pdb_to_seq"]
        dist_matrix: Optional[np.ndarray] = ctx["dist_matrix"]
        has_wt_cache: bool = bool(ctx["has_wt_cache"])
        score_mut_tuples = ctx["score_mut_tuples"]
        resolved_bb = ctx.get("resolved_bb")
        bb_ref = str(getattr(args, "backbone_ref", "background") or "background").strip().lower()
        is_wt_compound = bool(resolved_bb is not None and bb_ref == "wt")

        seq_positions: List[int] = []
        missing: List[str] = []
        for tok in pos_tokens:
            sp = pdb_to_seq.get(tok)
            if sp is None:
                missing.append(tok)
            else:
                seq_positions.append(sp)
        if missing:
            raise RuntimeError(
                f"Residue position(s) {', '.join(missing)} were not found on chain '{args.chain}' of '{os.path.basename(pdb_abs)}'."
            )

        if resolved_bb is not None:
            overlaps = [seq_to_pdb[sp] for sp in seq_positions if sp in resolved_bb.seq_positions]
            if overlaps:
                raise RuntimeError(
                    f"Combinatorial position(s) {', '.join(overlaps)} overlap fixed backbone mutation(s) "
                    f"({resolved_bb.pdb_str}). Remove overlapping position(s) or clear Backbone Muts."
                )
            ref_desc = (
                "mutated background ΔΔG(M | B)"
                if bb_ref == "background"
                else "original WT compound ΔΔG(B + M)"
            )
            _safe_print(
                f"[Backbone] Applying fixed mutation(s) {resolved_bb.pdb_str} "
                f"(seq: {resolved_bb.seq_str}) in {ref_desc} mode."
            )

        sites = build_site_specs(
            seq_positions,
            wt_seq,
            seq_to_pdb,
            exclude_wt_cys=args.exclude_wt_cys,
            exclude_wt_pro=args.exclude_wt_pro,
            exclude_mut_cys=args.exclude_mut_cys,
            exclude_mut_pro=args.exclude_mut_pro,
        )
        if not sites:
            raise RuntimeError("No valid target positions remained after amino-acid filtering.")

        k = len(sites)
        eff_max_muts = k if (args.max_mutations is None or args.max_mutations <= 0) else min(int(args.max_mutations), k)
        mut_counts = [len(s.mut_aas) for s in sites]
        space_size = combinatorial_space_size(k, eff_max_muts, mut_counts)
        full_space_size = combinatorial_space_size(k, k, mut_counts)

        if k > 4:
            _safe_print(
                f"[Combinatorial] WARNING: {k} positions selected (full combinatorial space = {full_space_size:,} variants; "
                f"grows exponentially as ~20^k)."
            )

        score_key = "wt_lora_pred" if args.skip_reverse else "combined_pred"

        def _state_to_eval_muts(st: Tuple[str, ...]) -> Tuple[Tuple[str, int, str], ...]:
            add_muts = state_to_mutations(sites, st)[0]
            if is_wt_compound and resolved_bb is not None:
                return tuple(sorted(list(resolved_bb.mut_tuples) + list(add_muts), key=lambda t: int(t[1])))
            return add_muts

        def _score_states(states: Sequence[Tuple[str, ...]]) -> List[Dict[str, float]]:
            muts_list = [_state_to_eval_muts(st) for st in states]
            return score_mut_tuples(muts_list, skip_reverse=bool(args.skip_reverse), quiet=True)

        visit_counts: Optional[Dict[Tuple[str, ...], int]] = None
        first_seen_step: Optional[Dict[Tuple[str, ...], int]] = None
        extra_wt_singles: Optional[Dict[Tuple[str, ...], float]] = None

        if args.strategy == "deterministic":
            _safe_print(
                f"[Combinatorial] Deterministic screen on {k} position(s) "
                f"({', '.join(s.pdb_label for s in sites)}), max_mutations={eff_max_muts}: "
                f"evaluating {space_size:,} non-WT variants..."
            )
            state_records: Dict[Tuple[str, ...], Dict[str, float]] = {}
            chunk_size = max(int(args.batch_size) * 4, 256)
            chunk: List[Tuple[str, ...]] = []
            done = 0
            t_det = time.perf_counter()
            last_print = 0.0

            def _flush_chunk(buf: List[Tuple[str, ...]]) -> None:
                nonlocal done, last_print
                if not buf:
                    return
                recs = _score_states(buf)
                for st, rec in zip(buf, recs):
                    state_records[st] = rec
                done += len(buf)
                now = time.perf_counter()
                if done >= space_size or (now - last_print) >= 0.5:
                    _safe_print(_format_progress_bar("Combinatorial [Det]", done, space_size, now - t_det))
                    last_print = now

            for st in iter_combinatorial_states(sites, max_mutations=eff_max_muts):
                chunk.append(st)
                if len(chunk) >= chunk_size:
                    _flush_chunk(chunk)
                    chunk = []
            _flush_chunk(chunk)
        else:
            _safe_print(
                f"[MCMC] Starting Metropolis-Hastings on {k} position(s) "
                f"({', '.join(s.pdb_label for s in sites)}), max_mutations={eff_max_muts} "
                f"(space={space_size:,}): T={args.temperature:.3f}, steps={args.mcmc_steps}, "
                f"chains={args.mcmc_chains}, seed={args.seed}..."
            )
            # Precompute fast WT-only singles at target positions from cached WT pass (zero extra forward passes)
            # so Tab 2 Singles & 2D Heatmap work out-of-the-box alongside MCMC multi-mutants.
            if has_wt_cache:
                wt_list = [s.wt_aa for s in sites]
                single_states: List[Tuple[str, ...]] = []
                for idx, site in enumerate(sites):
                    for aa in site.mut_aas:
                        cur = list(wt_list)
                        cur[idx] = aa
                        single_states.append(tuple(cur))
                if single_states:
                    single_muts = [_state_to_eval_muts(st) for st in single_states]
                    s_recs = score_mut_tuples(single_muts, skip_reverse=True, quiet=True)
                    extra_wt_singles = {st: r["wt_lora_pred"] for st, r in zip(single_states, s_recs)}

            # In Original-WT compound mode, the 0-additional-mutation state is fixed backbone B alone,
            # whose energy relative to original WT is E(B) rather than 0.0.
            base_wt_rec: Optional[Dict[str, float]] = None
            if is_wt_compound and resolved_bb is not None:
                base_wt_rec = score_mut_tuples(
                    [resolved_bb.mut_tuples], skip_reverse=bool(args.skip_reverse), quiet=True
                )[0]

            t_mcmc = time.perf_counter()
            last_print = 0.0

            def _mcmc_prog(step: int, total_steps: int, best_e: float, n_uniq: int, acc_r: float) -> None:
                nonlocal last_print
                now = time.perf_counter()
                if step == total_steps or step == 1 or (now - last_print) >= 0.4:
                    best_s = f"{best_e:+.2f}" if np.isfinite(best_e) else "N/A"
                    _safe_print(
                        _format_progress_bar(
                            "Combinatorial [MCMC]",
                            step,
                            total_steps,
                            now - t_mcmc,
                            extra=f"best={best_s}, uniq={n_uniq:,}, acc={acc_r * 100:.0f}%",
                        )
                    )
                    last_print = now

            mcmc_res = run_combinatorial_mcmc(
                sites=sites,
                score_batch_fn=_score_states,
                temperature=float(args.temperature),
                steps=int(args.mcmc_steps),
                n_chains=int(args.mcmc_chains),
                max_mutations=eff_max_muts,
                seed=int(args.seed),
                wt_record=base_wt_rec,
                score_key=score_key,
                progress_cb=_mcmc_prog,
            )
            state_records = mcmc_res["records"]
            visit_counts = mcmc_res["visit_counts"]
            first_seen_step = mcmc_res["first_seen_step"]
            _safe_print(
                f"[MCMC] Finished: {mcmc_res['n_unique_non_wt']:,} unique non-WT variants evaluated "
                f"({mcmc_res['model_evals']:,} model evals, {mcmc_res['cache_hits']:,} cache hits, "
                f"acceptance={mcmc_res['acceptance_rate'] * 100:.1f}%, best ΔΔG={mcmc_res['best_energy']:+.3f})."
            )

        unified_df, ranked_summary = build_combinatorial_output_df(
            sites=sites,
            state_records=state_records,
            pdb_file=pdb_abs,
            code=args.code,
            chain=str(args.chain),
            dist_matrix=dist_matrix,
            visit_counts=visit_counts,
            first_seen_step=first_seen_step,
            extra_wt_singles=extra_wt_singles,
            rank_col_prefer=score_key,
            backbone_mut_tuples=(resolved_bb.mut_tuples if is_wt_compound and resolved_bb is not None else None),
            seq_to_pdb=seq_to_pdb,
            backbone_mutation=(resolved_bb.pdb_str if resolved_bb is not None else None),
            backbone_ref=(bb_ref if resolved_bb is not None else None),
        )
        unified_df.to_csv(output_csv, index=False)

        n_singles = int((unified_df["n_mut"] == 1).sum()) if "n_mut" in unified_df.columns else 0
        n_multis = int((unified_df["n_mut"] >= 2).sum()) if "n_mut" in unified_df.columns else 0
        _safe_print(
            f"[Done] Wrote combinatorial screen CSV ({n_singles:,} singles + {n_multis:,} multi-mutants) "
            f"to '{output_csv}' in {time.perf_counter() - t_total:.1f}s total."
        )
        _print_top_summary(ranked_summary, strategy=args.strategy, max_rows=10)
        return 0
    finally:
        if os.path.isdir(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
