# vim: set expandtab shiftwidth=4 softtabstop=4:
"""Two-stage Fast Multi-Mutant Selection engine for ChimeraX-ESM-MSR.

Usable both as an importable library and as a standalone CLI script:
  Stage 1: Fast WT-pass single-mutant scan (`--mode singles --skip_reverse`)
  Select : Exact top-N max-sum k-mutant selection for order k in 2..10 (defaults to k=2 doubles;
           scales smoothly to N=1,000,000)
  Stage 2: Dual-view WT+MT rescoring of the top-N multi-mutants (`--input_csv ... --skip_additive --calculate_distances`)
  Merge  : Re-rank Stage-2 multi-mutants by combined_pred, compute rank_change, and emit a unified CSV
           containing both Stage-1 singles and Stage-2 re-ranked multi-mutants.
"""

from __future__ import annotations

import argparse
from array import array
import heapq
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

_MUT_SINGLE_RE = re.compile(r"^([A-Za-z])(-?\d+)([A-Za-z]?)([A-Za-z])$")

MIN_MULTI_ORDER = 2
MAX_MULTI_ORDER = 10

PosKey = Tuple[int, str]


def multi_order_label(order: int, *, title: bool = False) -> str:
    """Return a concise human-readable plural label for a multi-mutant order (2..10)."""
    k = int(order)
    if k == 2:
        return "Double Mutants" if title else "doubles"
    if k == 3:
        return "Triple Mutants" if title else "triples"
    if k == 4:
        return "Quad Mutants" if title else "quads"
    return f"{k}-Mutants" if title else f"{k}-mutants"

_UNIFIED_COL_ORDER = (
    "pdb_file",
    "code",
    "chain",
    "mut_type_renumbered",
    "mut_type_pdb",
    "wt_lora_pred",
    "mt_lora_pred",
    "combined_pred",
    "epi_pred",
    "combined_dddg_pred",
    "mt_lora_dddg_pred",
    "dist",
    "stage1_additive_pred",
    "additive_rank",
    "full_rank",
    "rank_change",
    "backbone_mutation",
    "backbone_ref",
)


def _parse_single_mut_token(mut_str: str) -> Optional[Tuple[str, int, str, str]]:
    """Parse a single PDB mutation token into (wt, res_num, icode, mut)."""
    if not mut_str or not isinstance(mut_str, str):
        return None
    m = _MUT_SINGLE_RE.match(mut_str.strip())
    if not m:
        return None
    wt, num_s, ic, mt = m.groups()
    return wt.upper(), int(num_s), ic.strip().upper(), mt.upper()


def _safe_print(text: str) -> None:
    """Print text safely even on non-UTF-8 consoles (e.g. Windows cp1252)."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        print(text, flush=True)
    except (UnicodeEncodeError, LookupError):
        ascii_text = (
            text.replace("\u0394\u0394G", "ddG")
            .replace("\u0394Rank", "dRank")
            .replace("\u00c5", "A")
            .replace("\u2014", "-")
            .encode(enc, errors="replace")
            .decode(enc, errors="replace")
        )
        print(ascii_text, flush=True)


def _read_pdb_heavy_atom_coords(pdb_file: str, chain: str) -> Dict[PosKey, List[Tuple[float, float, float]]]:
    """Read first-model heavy-atom coordinates per (res_num, icode) for a PDB chain (including MSE HETATM)."""
    target_chain = (chain or "").strip()
    res_coords: Dict[PosKey, List[Tuple[float, float, float]]] = {}
    saw_atom = False

    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ENDMDL") and saw_atom:
                break
            is_atom = line.startswith("ATOM  ")
            is_mse = line.startswith("HETATM") and len(line) >= 20 and line[17:20].strip().upper() == "MSE"
            if not (is_atom or is_mse) or len(line) < 54:
                continue
            saw_atom = True
            ch = line[21].strip()
            if target_chain and ch != target_chain:
                continue
            altloc = line[16].strip()
            if altloc and altloc not in ("A", "1"):
                continue
            atom_name = line[12:16].strip()
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            if elem == "H" or (not elem and atom_name.startswith("H")):
                continue
            try:
                res_num = int(line[22:26].strip())
                icode = line[26].strip().upper()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            res_coords.setdefault((res_num, icode), []).append((x, y, z))
    return res_coords


def compute_pdb_heavy_atom_distances(
    pdb_file: str,
    chain: str,
) -> Dict[Tuple[PosKey, PosKey], float]:
    """Compute minimum heavy-atom pairwise distances (Angstroms) between residues in a PDB chain.

    Pure stdlib + numpy implementation (no external bioinformatics dependencies).
    Returns a dict keyed by canonical ordered (pos_key_a, pos_key_b) with pos_key_a < pos_key_b.
    """
    if not pdb_file or not os.path.isfile(pdb_file):
        return {}

    res_coords = _read_pdb_heavy_atom_coords(pdb_file, chain)
    pos_keys = sorted(res_coords.keys())
    n_pos = len(pos_keys)
    if n_pos < 2:
        return {}

    coord_arrays = [np.asarray(res_coords[k], dtype=np.float32) for k in pos_keys]
    # Fast centroid + radius bounding filter to skip distant residue pairs quickly.
    centroids = np.stack([arr.mean(axis=0) for arr in coord_arrays], axis=0)
    radii = np.array(
        [float(np.linalg.norm(arr - c, axis=1).max()) if len(arr) > 1 else 0.0 for arr, c in zip(coord_arrays, centroids)],
        dtype=np.float32,
    )

    dists: Dict[Tuple[PosKey, PosKey], float] = {}
    for a in range(n_pos):
        arr_a = coord_arrays[a]
        ka = pos_keys[a]
        for b in range(a + 1, n_pos):
            arr_b = coord_arrays[b]
            diff = arr_a[:, None, :] - arr_b[None, :, :]
            min_d = float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
            dists[(ka, pos_keys[b])] = min_d
    return dists


def compute_allowed_pos_pairs_within_distance(
    pdb_file: str,
    chain: str,
    distance_threshold: float,
) -> Optional[Set[Tuple[PosKey, PosKey]]]:
    """Return canonical (pos_a, pos_b) residue pairs with min heavy-atom distance <= distance_threshold."""
    if distance_threshold is None or distance_threshold <= 0:
        return None
    if not pdb_file or not os.path.isfile(pdb_file):
        return None

    res_coords = _read_pdb_heavy_atom_coords(pdb_file, chain)
    pos_keys = sorted(res_coords.keys())
    n_pos = len(pos_keys)
    if n_pos < 2:
        return set()

    coord_arrays = [np.asarray(res_coords[k], dtype=np.float32) for k in pos_keys]
    centroids = np.stack([arr.mean(axis=0) for arr in coord_arrays], axis=0)
    radii = np.array(
        [float(np.linalg.norm(arr - c, axis=1).max()) if len(arr) > 1 else 0.0 for arr, c in zip(coord_arrays, centroids)],
        dtype=np.float32,
    )
    # Vectorized centroid distance matrix for fast triangle-inequality pruning.
    cdiff = centroids[:, None, :] - centroids[None, :, :]
    cdist = np.sqrt(np.sum(cdiff * cdiff, axis=2))
    thresh = float(distance_threshold)
    thresh_sq = thresh * thresh

    allowed: Set[Tuple[PosKey, PosKey]] = set()
    for a in range(n_pos):
        arr_a = coord_arrays[a]
        ra = radii[a]
        ka = pos_keys[a]
        for b in range(a + 1, n_pos):
            if float(cdist[a, b]) - ra - radii[b] > thresh:
                continue
            arr_b = coord_arrays[b]
            diff = arr_a[:, None, :] - arr_b[None, :, :]
            if float(np.min(np.sum(diff * diff, axis=2))) <= thresh_sq:
                allowed.add((ka, pos_keys[b]))
    return allowed


def compute_multi_min_distances(
    pdb_file: str,
    chain: str,
    mut_strings: Sequence[str],
) -> List[float]:
    """Compute minimum pairwise heavy-atom distance (A) among mutated residues for each multi-mutant."""
    if not mut_strings or not pdb_file or not os.path.isfile(pdb_file):
        return [float("nan")] * len(mut_strings)

    res_coords = _read_pdb_heavy_atom_coords(pdb_file, chain)
    if not res_coords:
        return [float("nan")] * len(mut_strings)

    coord_cache: Dict[PosKey, np.ndarray] = {
        k: np.asarray(v, dtype=np.float32) for k, v in res_coords.items() if v
    }
    pair_dist_cache: Dict[Tuple[PosKey, PosKey], float] = {}

    def _pair_dist(ka: PosKey, kb: PosKey) -> float:
        key = (ka, kb) if ka < kb else (kb, ka)
        cached = pair_dist_cache.get(key)
        if cached is not None:
            return cached
        aa = coord_cache.get(ka)
        ab = coord_cache.get(kb)
        if aa is None or ab is None:
            d = float("nan")
        else:
            diff = aa[:, None, :] - ab[None, :, :]
            d = float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
        pair_dist_cache[key] = d
        return d

    out: List[float] = []
    for raw in mut_strings:
        if not isinstance(raw, str) or ":" not in raw:
            out.append(float("nan"))
            continue
        pkeys: List[PosKey] = []
        for tok in raw.split(":"):
            parsed = _parse_single_mut_token(tok)
            if parsed is not None:
                pkeys.append((parsed[1], parsed[2]))
        if len(pkeys) < 2:
            out.append(float("nan"))
            continue
        best = float("inf")
        for a in range(len(pkeys)):
            for b in range(a + 1, len(pkeys)):
                d = _pair_dist(pkeys[a], pkeys[b])
                if np.isfinite(d) and d < best:
                    best = d
        out.append(best if np.isfinite(best) else float("nan"))
    return out


def _select_top_n_higher_order_multis(
    items: List[Tuple[float, int, str, str, str, Optional[str]]],
    order: int,
    top_n: int,
    min_seq_sep: int,
    allowed_pos_pairs: Optional[Set[Tuple[PosKey, PosKey]]],
    pdb_file_val: str,
    code_val: str,
    chain_val: str,
    all_have_renum: bool,
) -> pd.DataFrame:
    """Exact top-N additive k-mutant selector for order k >= 3 (zero same-position collisions).

    Groups mutations by residue position and sorts positions by their top single-mutant score.
      - Unconstrained (allowed_pos_pairs is None): exact duplicate-free two-level monotone tree
        (binary position-combination tree + within-position mutation-rank tree) in one max-heap.
      - Distance-constrained (allowed_pos_pairs is not None): (k-1)-core pruned exact A*
        branch-and-bound over partial k-cliques unified with within-position mutation-rank trees.
    """
    k = int(order)
    out_cols = ["pdb_file", "code", "chain", "mut_type_pdb"]
    if all_have_renum:
        out_cols.append("mut_type_renumbered")
    out_cols.extend(["stage1_additive_pred", "additive_rank"])

    # Group deduplicated singles by residue PosKey = (res_num, icode)
    by_pos: Dict[PosKey, List[Tuple[float, int, str, str, str, Optional[str]]]] = {}
    for entry in items:
        pk: PosKey = (entry[1], entry[2])
        by_pos.setdefault(pk, []).append(entry)

    if len(by_pos) < k:
        return pd.DataFrame(columns=out_cols)

    # Sort mutations within each position descending by score (items is already globally sorted!)
    # and sort positions descending by their best mutation score.
    pos_groups = sorted(
        by_pos.items(),
        key=lambda kv: (-kv[1][0][0], kv[0][0], kv[0][1]),
    )
    n_pos = len(pos_groups)

    pos_keys: List[PosKey] = [pk for pk, _ in pos_groups]
    pos_res_nums: List[int] = [pk[0] for pk in pos_keys]
    pos_scores: List[Tuple[float, ...]] = [tuple(e[0] for e in grp) for _, grp in pos_groups]
    pos_best: List[float] = [sc[0] for sc in pos_scores]
    pos_mut_pdb: List[Tuple[str, ...]] = [tuple(e[4] for e in grp) for _, grp in pos_groups]
    pos_mut_renum: Optional[List[Tuple[str, ...]]] = (
        [tuple(str(e[5]) for e in grp) for _, grp in pos_groups] if all_have_renum else None
    )
    pos_lens: List[int] = [len(sc) for sc in pos_scores]

    # Canonical sequence-order rank for formatting emitted k-mutants in ascending PDB order
    canon_order = {pk: idx for idx, pk in enumerate(sorted(pos_keys))}
    pos_canon_id: List[int] = [canon_order[pk] for pk in pos_keys]

    check_sep = min_seq_sep > 1
    sep_val = int(min_seq_sep)
    limit = int(top_n)
    zero_muts = (0,) * k

    heappop = heapq.heappop
    heappush = heapq.heappush

    selected_pdb: List[str] = []
    selected_renum: List[str] = []
    selected_sum: List[float] = []

    def _emit(pt: Tuple[int, ...], mt: Tuple[int, ...], total_score: float) -> None:
        # Sort the k chosen sites into canonical PDB residue order
        ordered_pairs = sorted(zip(pt, mt), key=lambda pm: pos_canon_id[pm[0]])
        selected_pdb.append(":".join(pos_mut_pdb[p][r] for p, r in ordered_pairs))
        if pos_mut_renum is not None:
            selected_renum.append(":".join(pos_mut_renum[p][r] for p, r in ordered_pairs))
        selected_sum.append(total_score)

    def _push_mut_children(heap_obj: list, neg_s: float, pt: Tuple[int, ...], mt: Tuple[int, ...], is_astar: bool) -> None:
        # Largest index with mt[s] > 0 (or 0 if all zeros) -> unique parent, zero duplicates
        start_t = 0
        for idx_r in range(k - 1, -1, -1):
            if mt[idx_r] > 0:
                start_t = idx_r
                break
        for t in range(start_t, k):
            p = pt[t]
            r = mt[t]
            nr = r + 1
            if nr < pos_lens[p]:
                new_neg = neg_s + pos_scores[p][r] - pos_scores[p][nr]
                new_mt = mt[:t] + (nr,) + mt[t + 1:]
                if is_astar:
                    heappush(heap_obj, (new_neg, 0, pt, new_mt))
                else:
                    heappush(heap_obj, (new_neg, pt, new_mt))

    if allowed_pos_pairs is None:
        # Fast exact two-level binary monotone tree (no visited set, no same-position collisions)
        root_pt = tuple(range(k))
        root_neg = -sum(pos_best[p] for p in root_pt)
        heap: List[Tuple[float, Tuple[int, ...], Tuple[int, ...]]] = [(root_neg, root_pt, zero_muts)]

        while heap and len(selected_pdb) < limit:
            neg_s, pt, mt = heappop(heap)

            # Phase A: expand position-combination binary tree when mt is all-zeros
            if mt == zero_muts:
                last_p = pt[k - 1]
                if last_p + 1 < n_pos:
                    c1_pt = pt[:-1] + (last_p + 1,)
                    c1_neg = neg_s + pos_best[last_p] - pos_best[last_p + 1]
                    heappush(heap, (c1_neg, c1_pt, zero_muts))

                b = k - 1
                while b > 0 and pt[b] == pt[b - 1] + 1:
                    b -= 1
                if b > 0 and pt[b] == pt[b - 1] + 2:
                    j = b - 1
                    old_p = pt[j]
                    new_p = old_p + 1
                    c2_pt = pt[:j] + (new_p,) + pt[j + 1:]
                    c2_neg = neg_s + pos_best[old_p] - pos_best[new_p]
                    heappush(heap, (c2_neg, c2_pt, zero_muts))

            # Check min_seq_sep validity (only skip emitting/mutation-expansion if violated)
            valid_pos = True
            if check_sep:
                for a in range(k):
                    ra = pos_res_nums[pt[a]]
                    for b_idx in range(a + 1, k):
                        if abs(ra - pos_res_nums[pt[b_idx]]) < sep_val:
                            valid_pos = False
                            break
                    if not valid_pos:
                        break
            if not valid_pos:
                continue

            _emit(pt, mt, -neg_s)
            _push_mut_children(heap, neg_s, pt, mt, is_astar=False)
    else:
        # Distance-constrained exact A* branch-and-bound over k-cliques (with (k-1)-core pruning)
        pk_to_idx = {pk: idx for idx, pk in enumerate(pos_keys)}
        adj_sets: List[Set[int]] = [set() for _ in range(n_pos)]
        for ka, kb in allowed_pos_pairs:
            ia = pk_to_idx.get(ka)
            ib = pk_to_idx.get(kb)
            if ia is None or ib is None or ia == ib:
                continue
            if check_sep and abs(pos_res_nums[ia] - pos_res_nums[ib]) < sep_val:
                continue
            adj_sets[ia].add(ib)
            adj_sets[ib].add(ia)

        # Iteratively prune nodes with degree < k - 1 (cannot belong to any k-clique)
        active = {i for i in range(n_pos) if len(adj_sets[i]) >= k - 1}
        changed = True
        while changed and len(active) >= k:
            changed = False
            drop = [i for i in active if sum(1 for nb in adj_sets[i] if nb in active) < k - 1]
            if drop:
                changed = True
                for i in drop:
                    active.remove(i)

        if len(active) < k:
            return pd.DataFrame(columns=out_cols)

        active_sorted = tuple(sorted(active))
        fwd_adj: Dict[int, Set[int]] = {
            i: {nb for nb in adj_sets[i] if nb > i and nb in active} for i in active_sorted
        }

        def _ub(pt_cur: Tuple[int, ...], cands_cur: Tuple[int, ...]) -> float:
            need = k - len(pt_cur)
            return sum(pos_best[p] for p in pt_cur) + sum(pos_best[q] for q in cands_cur[:need])

        # Unified max-heap: (neg_score_or_ub, is_partial, pt, mt_or_cands)
        # is_partial == 0 (complete k-mutant) sorts ahead of is_partial == 1 (partial clique) on ties.
        astar_heap: List[Tuple[float, int, Tuple[int, ...], Tuple[int, ...]]] = [
            (-_ub((), active_sorted), 1, (), active_sorted)
        ]

        while astar_heap and len(selected_pdb) < limit:
            neg_val, is_partial, pt, payload = heappop(astar_heap)
            if is_partial == 0:
                _emit(pt, payload, -neg_val)
                _push_mut_children(astar_heap, neg_val, pt, payload, is_astar=True)
            else:
                cands = payload
                need = k - len(pt)
                first = cands[0]
                rest = cands[1:]
                # Branch 1: exclude `first`
                if len(rest) >= need:
                    heappush(astar_heap, (-_ub(pt, rest), 1, pt, rest))
                # Branch 2: include `first`
                new_pt = pt + (first,)
                if len(new_pt) == k:
                    exact_s = sum(pos_best[p] for p in new_pt)
                    heappush(astar_heap, (-exact_s, 0, new_pt, zero_muts))
                else:
                    nbrs = fwd_adj[first]
                    new_cands = tuple(q for q in rest if q in nbrs)
                    if len(new_cands) >= k - len(new_pt):
                        heappush(astar_heap, (-_ub(new_pt, new_cands), 1, new_pt, new_cands))

    count = len(selected_pdb)
    data: Dict[str, object] = {
        "pdb_file": pdb_file_val,
        "code": code_val,
        "chain": chain_val,
        "mut_type_pdb": selected_pdb,
    }
    if pos_mut_renum is not None:
        data["mut_type_renumbered"] = selected_renum
    data["stage1_additive_pred"] = np.asarray(selected_sum, dtype=np.float64)
    data["additive_rank"] = np.arange(1, count + 1, dtype=np.int64)
    return pd.DataFrame(data)


def select_top_n_additive_multis(
    singles_df: pd.DataFrame,
    top_n: int = 1000,
    order: int = 2,
    score_col: str = "wt_lora_pred",
    exclude_wt_cys: bool = False,
    exclude_wt_pro: bool = False,
    exclude_mut_cys: bool = False,
    exclude_mut_pro: bool = False,
    min_seq_sep: int = 1,
    allowed_pos_pairs: Optional[Set[Tuple[PosKey, PosKey]]] = None,
) -> pd.DataFrame:
    """Select the exact top-N k-mutants (order k in 2..10) maximizing additive sum of single scores."""
    k = int(order)
    if k < MIN_MULTI_ORDER or k > MAX_MULTI_ORDER:
        raise ValueError(f"order must be between {MIN_MULTI_ORDER} and {MAX_MULTI_ORDER}, got {order}.")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}.")

    if k == 2:
        return select_top_n_additive_doubles(
            singles_df=singles_df,
            top_n=top_n,
            score_col=score_col,
            exclude_wt_cys=exclude_wt_cys,
            exclude_wt_pro=exclude_wt_pro,
            exclude_mut_cys=exclude_mut_cys,
            exclude_mut_pro=exclude_mut_pro,
            min_seq_sep=min_seq_sep,
            allowed_pos_pairs=allowed_pos_pairs,
        )

    has_renum_in = "mut_type_renumbered" in singles_df.columns if singles_df is not None else False
    base_cols = ["pdb_file", "code", "chain", "mut_type_pdb"]
    if has_renum_in:
        base_cols.append("mut_type_renumbered")
    base_cols.extend(["stage1_additive_pred", "additive_rank"])

    if singles_df is None or singles_df.empty:
        return pd.DataFrame(columns=base_cols)
    if "mut_type_pdb" not in singles_df.columns:
        raise ValueError("singles_df must contain a 'mut_type_pdb' column.")
    if score_col not in singles_df.columns:
        raise ValueError(f"singles_df must contain score column '{score_col}'.")

    ex_wt: Set[str] = set()
    if exclude_wt_cys:
        ex_wt.add("C")
    if exclude_wt_pro:
        ex_wt.add("P")
    ex_mt: Set[str] = set()
    if exclude_mut_cys:
        ex_mt.add("C")
    if exclude_mut_pro:
        ex_mt.add("P")

    score_vals = pd.to_numeric(singles_df[score_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    pdb_mut_col = singles_df["mut_type_pdb"].tolist()
    renum_mut_col = singles_df["mut_type_renumbered"].tolist() if has_renum_in else None

    pdb_file_val = str(singles_df["pdb_file"].iloc[0]) if "pdb_file" in singles_df.columns else ""
    code_val = str(singles_df["code"].iloc[0]) if "code" in singles_df.columns else "protein"
    chain_val = str(singles_df["chain"].iloc[0]) if "chain" in singles_df.columns else "A"

    dedup: Dict[str, Tuple[float, int, str, str, str, Optional[str]]] = {}
    all_have_renum = has_renum_in
    for idx, raw_mut in enumerate(pdb_mut_col):
        sc = float(score_vals[idx])
        if not np.isfinite(sc) or not isinstance(raw_mut, str):
            continue
        parsed = _parse_single_mut_token(raw_mut)
        if parsed is None:
            continue
        wt, res_num, icode, mt = parsed
        if wt in ex_wt or mt in ex_mt:
            continue
        canon_mut = f"{wt}{res_num}{icode}{mt}"
        renum_s: Optional[str] = None
        if renum_mut_col is not None:
            rv = renum_mut_col[idx]
            if pd.notna(rv) and str(rv).strip():
                renum_s = str(rv).strip()
            else:
                all_have_renum = False
        prev = dedup.get(canon_mut)
        if prev is None or sc > prev[0]:
            dedup[canon_mut] = (sc, res_num, icode, mt, canon_mut, renum_s)

    if len(dedup) < k:
        out_cols = ["pdb_file", "code", "chain", "mut_type_pdb"]
        if all_have_renum:
            out_cols.append("mut_type_renumbered")
        out_cols.extend(["stage1_additive_pred", "additive_rank"])
        return pd.DataFrame(columns=out_cols)

    items = sorted(dedup.values(), key=lambda t: (-t[0], t[1], t[2], t[3]))
    return _select_top_n_higher_order_multis(
        items=items,
        order=k,
        top_n=top_n,
        min_seq_sep=min_seq_sep,
        allowed_pos_pairs=allowed_pos_pairs,
        pdb_file_val=pdb_file_val,
        code_val=code_val,
        chain_val=chain_val,
        all_have_renum=all_have_renum,
    )


def select_top_n_additive_doubles(
    singles_df: pd.DataFrame,
    top_n: int = 1000,
    score_col: str = "wt_lora_pred",
    exclude_wt_cys: bool = False,
    exclude_wt_pro: bool = False,
    exclude_mut_cys: bool = False,
    exclude_mut_pro: bool = False,
    min_seq_sep: int = 1,
    allowed_pos_pairs: Optional[Set[Tuple[PosKey, PosKey]]] = None,
) -> pd.DataFrame:
    """Select the exact top-N double mutants maximizing additive score_i + score_j.

    Uses a duplicate-free, visited-set-free monotone tree best-first max-heap over
    upper-triangular pairs (i, j) with 0 <= i < j < S:
      - Root: (0, 1)
      - Right child: (i, j + 1) when j + 1 < S
      - Down-diagonal child: (i + 1, i + 2) ONLY when j == i + 1 and i + 2 < S
    Every pair has a unique parent with sum >= child sum -> exact descending order,
    O(N log S) time, and O(S) heap memory (scales smoothly to top_n = 1,000,000).
    """
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}.")

    has_renum_in = "mut_type_renumbered" in singles_df.columns
    base_cols = ["pdb_file", "code", "chain", "mut_type_pdb"]
    if has_renum_in:
        base_cols.append("mut_type_renumbered")
    base_cols.extend(["stage1_additive_pred", "additive_rank"])

    if singles_df is None or singles_df.empty:
        return pd.DataFrame(columns=base_cols)

    if "mut_type_pdb" not in singles_df.columns:
        raise ValueError("singles_df must contain a 'mut_type_pdb' column.")
    if score_col not in singles_df.columns:
        raise ValueError(f"singles_df must contain score column '{score_col}'.")

    ex_wt: Set[str] = set()
    if exclude_wt_cys:
        ex_wt.add("C")
    if exclude_wt_pro:
        ex_wt.add("P")
    ex_mt: Set[str] = set()
    if exclude_mut_cys:
        ex_mt.add("C")
    if exclude_mut_pro:
        ex_mt.add("P")

    score_vals = pd.to_numeric(singles_df[score_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    pdb_mut_col = singles_df["mut_type_pdb"].tolist()
    renum_mut_col = singles_df["mut_type_renumbered"].tolist() if has_renum_in else None

    pdb_file_val = str(singles_df["pdb_file"].iloc[0]) if "pdb_file" in singles_df.columns else ""
    code_val = str(singles_df["code"].iloc[0]) if "code" in singles_df.columns else "protein"
    chain_val = str(singles_df["chain"].iloc[0]) if "chain" in singles_df.columns else "A"

    # Parse, filter, and deduplicate singles (keeping highest score if a single repeats).
    dedup: Dict[str, Tuple[float, int, str, str, str, Optional[str]]] = {}
    all_have_renum = has_renum_in
    for idx, raw_mut in enumerate(pdb_mut_col):
        sc = float(score_vals[idx])
        if not np.isfinite(sc):
            continue
        if not isinstance(raw_mut, str):
            continue
        parsed = _parse_single_mut_token(raw_mut)
        if parsed is None:
            continue
        wt, res_num, icode, mt = parsed
        if wt in ex_wt or mt in ex_mt:
            continue
        canon_mut = f"{wt}{res_num}{icode}{mt}"
        renum_s: Optional[str] = None
        if renum_mut_col is not None:
            rv = renum_mut_col[idx]
            if pd.notna(rv) and str(rv).strip():
                renum_s = str(rv).strip()
            else:
                all_have_renum = False

        prev = dedup.get(canon_mut)
        if prev is None or sc > prev[0]:
            dedup[canon_mut] = (sc, res_num, icode, mt, canon_mut, renum_s)

    if len(dedup) < 2:
        out_cols = ["pdb_file", "code", "chain", "mut_type_pdb"]
        if all_have_renum:
            out_cols.append("mut_type_renumbered")
        out_cols.extend(["stage1_additive_pred", "additive_rank"])
        return pd.DataFrame(columns=out_cols)

    # Sort descending by score; deterministic tie-break on (res_num, icode, mut).
    items = sorted(dedup.values(), key=lambda t: (-t[0], t[1], t[2], t[3]))
    n_singles = len(items)

    scores = [t[0] for t in items]
    res_nums = [t[1] for t in items]
    pos_keys: List[PosKey] = [(t[1], t[2]) for t in items]
    mut_pdb = [t[4] for t in items]
    mut_renum = [t[5] for t in items] if all_have_renum else None

    # Precompute integer position rank for fast O(1) canonical ordering in the output builder.
    unique_pos_sorted = sorted(set(pos_keys))
    pos_to_id = {pk: idx for idx, pk in enumerate(unique_pos_sorted)}
    pos_ids = [pos_to_id[pk] for pk in pos_keys]

    # Precompute integer allowed_id_pairs set if distance filtering is active.
    allowed_id_pairs: Optional[Set[Tuple[int, int]]] = None
    if allowed_pos_pairs is not None:
        allowed_id_pairs = set()
        for ka, kb in allowed_pos_pairs:
            ia = pos_to_id.get(ka)
            ib = pos_to_id.get(kb)
            if ia is not None and ib is not None and ia != ib:
                allowed_id_pairs.add((ia, ib) if ia < ib else (ib, ia))

    # Tree-structured best-first max-heap over (i, j) with 0 <= i < j < n_singles.
    heap: List[Tuple[float, int, int]] = [(-(scores[0] + scores[1]), 0, 1)]
    heappop = heapq.heappop
    heappush = heapq.heappush
    heapreplace = heapq.heapreplace

    out_i = array("I")
    out_j = array("I")
    out_sum = array("d")
    append_i = out_i.append
    append_j = out_j.append
    append_sum = out_sum.append

    check_sep = min_seq_sep > 1
    sep_val = int(min_seq_sep)
    check_dist = allowed_id_pairs is not None
    limit = int(top_n)
    last_idx = n_singles - 1
    count = 0

    while heap and count < limit:
        neg_s, i, j = heap[0]
        next_j = j + 1
        spawn_diag = (j == i + 1) and (i + 2 < n_singles)

        if next_j < n_singles:
            heapreplace(heap, (-(scores[i] + scores[next_j]), i, next_j))
            if spawn_diag:
                ni = i + 1
                heappush(heap, (-(scores[ni] + scores[ni + 1]), ni, ni + 1))
        elif spawn_diag:
            ni = i + 1
            heapreplace(heap, (-(scores[ni] + scores[ni + 1]), ni, ni + 1))
        else:
            heappop(heap)

        pi = pos_ids[i]
        pj = pos_ids[j]
        if pi == pj:
            continue
        if check_sep and abs(res_nums[i] - res_nums[j]) < sep_val:
            continue
        if check_dist:
            pair_id = (pi, pj) if pi < pj else (pj, pi)
            if pair_id not in allowed_id_pairs:  # type: ignore[operator]
                continue

        if pi < pj:
            append_i(i)
            append_j(j)
        else:
            append_i(j)
            append_j(i)
        append_sum(-neg_s)
        count += 1

    # Build canonical double strings in tight list comprehensions (fast even at 1,000,000 rows).
    mp = mut_pdb
    double_pdb = [f"{mp[a]}:{mp[b]}" for a, b in zip(out_i, out_j)]

    data: Dict[str, object] = {
        "pdb_file": pdb_file_val,
        "code": code_val,
        "chain": chain_val,
        "mut_type_pdb": double_pdb,
    }
    if mut_renum is not None:
        mr = mut_renum
        data["mut_type_renumbered"] = [f"{mr[a]}:{mr[b]}" for a, b in zip(out_i, out_j)]

    data["stage1_additive_pred"] = np.frombuffer(out_sum, dtype=np.float64).copy()
    data["additive_rank"] = np.arange(1, count + 1, dtype=np.int64)

    return pd.DataFrame(data)


def merge_stage1_and_stage2(
    singles_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    stage2_df: pd.DataFrame,
    original_pdb_file: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Merge Stage-2 rescored doubles with Stage-1 additive ranks, re-rank, and unify with Stage-1 singles.

    Returns (unified_df, reranked_doubles_df).
    """
    sel_cols = ["mut_type_pdb", "stage1_additive_pred", "additive_rank"]
    sel_meta = selected_df[sel_cols].drop_duplicates(subset=["mut_type_pdb"])

    doubles = stage2_df.merge(sel_meta, on="mut_type_pdb", how="left")

    # Re-rank descending by combined_pred (fallback to wt_lora_pred if combined_pred unavailable).
    rank_col = "combined_pred" if (
        "combined_pred" in doubles.columns
        and pd.to_numeric(doubles["combined_pred"], errors="coerce").notna().any()
    ) else "wt_lora_pred"

    doubles["_sort_score"] = pd.to_numeric(doubles[rank_col], errors="coerce")
    doubles["_sort_add_rank"] = pd.to_numeric(doubles["additive_rank"], errors="coerce").fillna(10**12)
    doubles = doubles.sort_values(
        by=["_sort_score", "_sort_add_rank"],
        ascending=[False, True],
        na_position="last",
        kind="mergesort",
    ).drop(columns=["_sort_score", "_sort_add_rank"]).reset_index(drop=True)

    doubles["full_rank"] = np.arange(1, len(doubles) + 1, dtype=np.int64)
    add_rank_num = pd.to_numeric(doubles["additive_rank"], errors="coerce")
    doubles["rank_change"] = (add_rank_num - doubles["full_rank"]).astype("Int64")

    singles_out = singles_df.copy()
    if original_pdb_file:
        if "pdb_file" in singles_out.columns:
            singles_out["pdb_file"] = original_pdb_file
        if "pdb_file" in doubles.columns:
            doubles["pdb_file"] = original_pdb_file

    # Align columns cleanly (Stage-1 singles retain wt_lora_pred and NaN for Stage-2-only columns).
    unified = pd.concat([singles_out, doubles], ignore_index=True, sort=False)

    ordered = [c for c in _UNIFIED_COL_ORDER if c in unified.columns]
    extras = [c for c in unified.columns if c not in ordered]
    unified = unified[ordered + extras]

    return unified, doubles


def _run_inference_stage(cmd: Sequence[str], cwd: str, env: Dict[str, str], stage_label: str) -> None:
    """Run an inference.py subprocess while streaming stdout/stderr unbuffered."""
    _safe_print(f"{stage_label} Command: {' '.join(cmd)}")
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
        raise RuntimeError(f"{stage_label} failed with exit code {rc}.")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Two-stage Fast Multi-Mutant Selection runner for ESM-MSR (orders 2..10)."
    )
    p.add_argument("--repo_dir", type=str, required=True, help="Path to esm-msr repository root.")
    p.add_argument("--pdb_file", type=str, required=True, help="Path to input PDB structure.")
    p.add_argument("--code", type=str, default="protein", help="Protein code identifier.")
    p.add_argument("--chain", type=str, default="A", help="Target chain ID.")
    p.add_argument("--output_csv", type=str, required=True, help="Path to unified output CSV.")
    p.add_argument("--top_n", type=int, default=1000, help="Number of top additive multi-mutants to rescore (1..1,000,000).")
    p.add_argument(
        "--order",
        type=int,
        default=2,
        help=f"Multi-mutant order k (number of simultaneous mutations, {MIN_MULTI_ORDER}..{MAX_MULTI_ORDER}; default: 2 = doubles).",
    )
    p.add_argument("--backbone", type=str, default=None, choices=["esm3_sm_open_v0", "esmc_600m", "esmc_300m", "esmc_6b"],
                   help="Pretrained base model backbone ('esm3_sm_open_v0', 'esmc_600m', 'esmc_300m', 'esmc_6b'). Default: checkpoint hparams.")
    p.add_argument("--zero_shot", action="store_true", help="Canonical zero-shot preset (independent masking, calibration disabled, no checkpoint required).")
    p.add_argument("--checkpoint_path", type=str, default=None, help="Path to LoRA checkpoint (.safetensors/.pt/.ckpt) or hf:// URI. Optional when --zero_shot or --sigma 0 is set.")
    p.add_argument("--lora_config", type=str, default=None, help="Optional path to lora_config JSON.")
    p.add_argument("--hparams_path", type=str, default=None, help="Optional path to hparams.yaml.")
    p.add_argument("--base_model_loc", type=str, default=None, help="Optional local ESM3 weights directory.")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (cuda, cuda:0, mps, cpu).")
    p.add_argument("--model_dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--batch_size", type=int, default=16, help="Inference batch size.")
    p.add_argument("--sigma", type=float, default=1.0, help="Tied multiplier for both WT and MT LoRA alpha.")
    p.add_argument("--lora_alpha_wt", type=float, default=None, help="Direct override for WT LoRA alpha (replaces hparams alpha_wt * sigma).")
    p.add_argument("--lora_alpha_mt", type=float, default=None, help="Direct override for MT LoRA alpha (replaces hparams alpha_mt * sigma).")
    p.add_argument("--mask_strategy", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--mask_strategy_wt", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--mask_strategy_mt", type=str, default=None, choices=["none", "marginal", "independent"])
    p.add_argument("--plddt_mode", type=str, default=None, choices=["zero", "one", "infer"])
    p.add_argument("--disable_calibration", action="store_true", help="Bypass WT/MT affine calibration heads (raw LLR sums).")
    p.add_argument("--cal_scale_wt", type=float, default=None, help="Optional manual WT calibration scale (> 0).")
    p.add_argument("--cal_bias_wt", type=float, default=None, help="Optional manual WT calibration bias.")
    p.add_argument("--cal_scale_mt", type=float, default=None, help="Optional manual MT calibration scale (> 0).")
    p.add_argument("--cal_bias_mt", type=float, default=None, help="Optional manual MT calibration bias.")
    p.add_argument("--screen_residues", type=str, default=None, help="Comma-separated PDB residue indices to screen.")
    p.add_argument("--screen_residues_except", type=str, default=None, help="Comma-separated PDB residue indices to exclude.")
    p.add_argument("--skip_fix_noncanonical", action="store_true", help="Skip non-canonical residue fixing.")
    p.add_argument("--distance_threshold", type=float, default=None, help="Optional max heavy-atom distance (A) for pairing.")
    p.add_argument("--exclude_wt_cys", action="store_true", help="Exclude WT Cysteine positions from double pairing.")
    p.add_argument("--exclude_wt_pro", action="store_true", help="Exclude WT Proline positions from double pairing.")
    p.add_argument("--exclude_mut_cys", action="store_true", help="Exclude mutations to Cysteine from double pairing.")
    p.add_argument("--exclude_mut_pro", action="store_true", help="Exclude mutations to Proline from double pairing.")
    p.add_argument("--min_seq_sep", type=int, default=1, help="Minimum sequence index separation between paired residues.")
    p.add_argument("--backbone_mutation", type=str, default=None, help="Optional PDB-numbered fixed backbone mutation(s) (e.g. A12C:D15E).")
    p.add_argument(
        "--backbone_ref",
        type=str,
        default="background",
        choices=["background", "wt"],
        help="Backbone mutation reference frame: 'background' (mutated bg ΔΔG | B) or 'wt' (original WT compound B+M).",
    )
    p.add_argument("--keep_intermediates", action="store_true", help="Keep intermediate Stage-1/Stage-2 files alongside output_csv.")
    return p


def _print_top_summary(doubles_df: pd.DataFrame, max_rows: int = 10, order: int = 2) -> None:
    lbl_title = multi_order_label(order, title=True)
    if doubles_df.empty:
        _safe_print(f"[Summary] No Stage-2 {multi_order_label(order)} produced.")
        return
    _safe_print(f"\n[Summary] Top {min(max_rows, len(doubles_df))} Re-Ranked {lbl_title}:")
    top_rows = doubles_df.head(max_rows)
    mut_w = max(16, min(64, max((len(str(m)) for m in top_rows["mut_type_pdb"].tolist()), default=16)))
    header = (
        f"{'Rank':>4}  {'Mutation':<{mut_w}}  {'Comb ΔΔG':>9}  {'Stg1 Add':>9}  "
        f"{'Epistasis':>9}  {'ΔRank':>6}  {'Dist(Å)':>7}"
    )
    _safe_print(header)
    _safe_print("-" * len(header))
    for row in top_rows.itertuples(index=False):
        r = getattr(row, "full_rank", "")
        mut = getattr(row, "mut_type_pdb", "")
        comb = getattr(row, "combined_pred", np.nan)
        s1 = getattr(row, "stage1_additive_pred", np.nan)
        epi = getattr(row, "epi_pred", np.nan)
        rc = getattr(row, "rank_change", None)
        dist = getattr(row, "dist", np.nan)
        comb_s = f"{comb:+9.3f}" if pd.notna(comb) else f"{'N/A':>9}"
        s1_s = f"{s1:+9.3f}" if pd.notna(s1) else f"{'N/A':>9}"
        epi_s = f"{epi:+9.3f}" if pd.notna(epi) else f"{'N/A':>9}"
        if pd.notna(rc):
            rc_i = int(rc)
            rc_s = f"{rc_i:+6d}" if rc_i != 0 else f"{0:>6d}"
        else:
            rc_s = f"{'N/A':>6}"
        dist_s = f"{dist:7.2f}" if pd.notna(dist) else f"{'N/A':>7}"
        _safe_print(f"{r:>4}  {mut:<{mut_w}}  {comb_s}  {s1_s}  {epi_s}  {rc_s}  {dist_s}")


def _common_model_args(args: argparse.Namespace) -> List[str]:
    """Build shared inference.py CLI flags forwarded to both Stage 1 and Stage 2."""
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

    if args.top_n < 1 or args.top_n > 1_000_000:
        parser.error("--top_n must be between 1 and 1,000,000.")
    if args.order < MIN_MULTI_ORDER or args.order > MAX_MULTI_ORDER:
        parser.error(f"--order must be between {MIN_MULTI_ORDER} and {MAX_MULTI_ORDER}.")
    if args.screen_residues and args.screen_residues_except:
        parser.error("--screen_residues and --screen_residues_except are mutually exclusive.")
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
    inference_py = os.path.join(repo_dir, "src", "esm_msr", "inference.py")
    if not os.path.isfile(inference_py):
        raise FileNotFoundError(f"Could not locate inference.py at '{inference_py}'.")

    pdb_abs = os.path.abspath(os.path.expanduser(args.pdb_file))
    if not os.path.isfile(pdb_abs):
        raise FileNotFoundError(f"Input PDB file not found: '{pdb_abs}'.")

    output_csv = os.path.abspath(os.path.expanduser(args.output_csv))
    output_dir = os.path.dirname(output_csv) or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    # Prepare writable working directory
    if args.keep_intermediates:
        stem = os.path.splitext(os.path.basename(output_csv))[0]
        work_dir = os.path.join(output_dir, f"{stem}_fast_doubles_work")
        os.makedirs(work_dir, exist_ok=True)
        cleanup_work = False
    else:
        work_dir = tempfile.mkdtemp(prefix="esm_msr_fast_doubles_")
        cleanup_work = True

    env = os.environ.copy()
    repo_src = os.path.join(repo_dir, "src")
    prev_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{prev_pypath}" if prev_pypath else repo_src
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t_total = time.perf_counter()
    try:
        # Copy structure into work_dir so *_inference_prep.pdb never pollutes the user's folder.
        work_pdb = os.path.join(work_dir, os.path.basename(pdb_abs))
        shutil.copy2(pdb_abs, work_pdb)

        # Convert mmCIF inputs once into work_dir (including multi-char chain remapping, e.g. 'AA' -> 'A')
        # so Stage 1, heavy-atom distance calculation, and Stage 2 share one clean PDB + 1-char chain ID.
        stage_pdb = work_pdb
        stage_chain = args.chain
        if os.path.splitext(work_pdb)[1].lower() in (".cif", ".mmcif") and not args.backbone_mutation:
            if repo_src not in sys.path:
                sys.path.insert(0, repo_src)
            from esm_msr.preprocess import convert_mmcif_to_pdb

            converted_pdb = os.path.join(work_dir, "input_from_cif.pdb")
            stage_pdb, mapped_chain = convert_mmcif_to_pdb(work_pdb, converted_pdb, target_chain=args.chain)
            if mapped_chain is not None:
                stage_chain = mapped_chain

        stage1_csv = os.path.join(work_dir, "stage1_singles.csv")
        stage2_input_csv = os.path.join(work_dir, "stage2_input_doubles.csv")
        stage2_csv = os.path.join(work_dir, "stage2_doubles.csv")

        resolved_bb = None
        bb_seq_to_pdb: Optional[Dict[int, str]] = None
        bb_wt_score = 0.0
        bb_ref = str(getattr(args, "backbone_ref", "background") or "background").strip().lower()

        if args.backbone_mutation:
            cur_dir = os.path.dirname(os.path.abspath(__file__))
            if cur_dir not in sys.path:
                sys.path.insert(0, cur_dir)
            from backbone_screen import (
                _prepare_structure_and_mapping,
                build_backbone_screening_df,
                combine_with_backbone,
                resolve_backbone_mutations,
            )

            stage_pdb, stage_chain, wt_seq, seq_to_pdb, pdb_to_seq, _ = _prepare_structure_and_mapping(
                pdb_abs,
                args.chain,
                work_dir,
                repo_src,
                args.skip_fix_noncanonical,
                need_dist_matrix=False,
            )
            bb_seq_to_pdb = seq_to_pdb
            resolved_bb = resolve_backbone_mutations(
                args.backbone_mutation, wt_seq, seq_to_pdb, pdb_to_seq, chain=args.chain
            )
            ref_desc = (
                "mutated background ΔΔG(M | B)"
                if bb_ref == "background"
                else "original WT compound ΔΔG(B + M)"
            )
            _safe_print(
                f"[Backbone] Applying fixed mutation(s) {resolved_bb.pdb_str} "
                f"(seq: {resolved_bb.seq_str}) in {ref_desc} mode (fixed positions locked)."
            )

            # Build Stage-1 singles input with fixed backbone positions locked/excluded
            s1_input_df = build_backbone_screening_df(
                wt_seq=wt_seq,
                seq_to_pdb=seq_to_pdb,
                pdb_to_seq=pdb_to_seq,
                resolved_bb=resolved_bb,
                backbone_ref="background",
                pdb_file=stage_pdb,
                code=args.code,
                chain=stage_chain,
                mode="singles",
                screen_residues=args.screen_residues,
                screen_residues_except=args.screen_residues_except,
            )
            if bb_ref == "wt":
                # Also evaluate the fixed backbone B alone in the same cached WT pass so Stage-1
                # additive scores and unified singles sit on the exact original-WT ΔΔG scale.
                bb_row = pd.DataFrame(
                    [
                        {
                            "pdb_file": stage_pdb,
                            "code": args.code,
                            "chain": stage_chain,
                            "mut_type_renumbered": resolved_bb.seq_str,
                            "mut_type_pdb": resolved_bb.pdb_str,
                        }
                    ]
                )
                s1_input_df = pd.concat([bb_row, s1_input_df], ignore_index=True)

            stage1_input_csv = os.path.join(work_dir, "stage1_input_singles.csv")
            s1_input_df.to_csv(stage1_input_csv, index=False)

            # -------- Stage 1: Fast WT-pass singles scan (backbone-aware) --------
            _safe_print(
                f"[Stage 1/2] Running fast WT-pass single-mutant scan on {os.path.basename(pdb_abs)} "
                f"(chain {args.chain}, fixed: {resolved_bb.pdb_str})..."
            )
            stage1_cmd = [
                sys.executable, "-u", inference_py,
                "--input_csv", stage1_input_csv,
                "--skip_reverse",
                "--skip_additive",
                "--skip_fix_noncanonical",
                "--output_csv", stage1_csv,
            ] + _common_model_args(args)
            if bb_ref == "background":
                stage1_cmd.extend(["--backbone_mutation", resolved_bb.seq_str])
        else:
            # -------- Stage 1: Fast WT-pass all-singles scan --------
            _safe_print(f"[Stage 1/2] Running fast WT-pass single-mutant scan on {os.path.basename(pdb_abs)} (chain {args.chain})...")
            stage1_cmd = [
                sys.executable, "-u", inference_py,
                "--pdb_file", stage_pdb,
                "--code", args.code,
                "--chain", stage_chain,
                "--mode", "singles",
                "--skip_reverse",
                "--output_csv", stage1_csv,
            ] + _common_model_args(args)

            if args.screen_residues:
                sr = args.screen_residues.strip()
                stage1_cmd.append(f"--screen_residues={sr}") if sr.startswith("-") else stage1_cmd.extend(["--screen_residues", sr])
            if args.screen_residues_except:
                sre = args.screen_residues_except.strip()
                stage1_cmd.append(f"--screen_residues_except={sre}") if sre.startswith("-") else stage1_cmd.extend(["--screen_residues_except", sre])
            if args.skip_fix_noncanonical:
                stage1_cmd.append("--skip_fix_noncanonical")

        t1 = time.perf_counter()
        if run_inference_fn is not None:
            run_inference_fn(stage1_cmd, work_dir, env, "[Stage 1/2]")
        else:
            _run_inference_stage(stage1_cmd, cwd=work_dir, env=env, stage_label="[Stage 1/2]")
        if not os.path.isfile(stage1_csv):
            raise RuntimeError(f"Stage 1 completed but did not write expected CSV: '{stage1_csv}'.")
        _safe_print(f"[Stage 1/2] Completed in {time.perf_counter() - t1:.1f}s.")

        # -------- Selection: Exact Top-N additive multi-mutants --------
        singles_df = pd.read_csv(stage1_csv, dtype={"chain": str})
        if singles_df.empty:
            raise RuntimeError("Stage 1 produced 0 single-mutant predictions.")

        if resolved_bb is not None and bb_ref == "wt":
            bb_mask = singles_df["mut_type_renumbered"].astype(str) == resolved_bb.seq_str
            if bool(bb_mask.any()):
                bb_val = float(pd.to_numeric(singles_df.loc[bb_mask, "wt_lora_pred"], errors="coerce").iloc[0])
                if np.isfinite(bb_val):
                    bb_wt_score = bb_val
                singles_df = singles_df.loc[~bb_mask].reset_index(drop=True)
            if singles_df.empty:
                raise RuntimeError("Stage 1 produced 0 non-fixed single-mutant predictions.")

        stage1_pdb_used = str(singles_df["pdb_file"].iloc[0]) if "pdb_file" in singles_df.columns else stage_pdb
        if not os.path.isfile(stage1_pdb_used):
            stage1_pdb_used = stage_pdb

        allowed_pairs = None
        if args.distance_threshold is not None and args.distance_threshold > 0:
            allowed_pairs = compute_allowed_pos_pairs_within_distance(
                stage1_pdb_used, stage_chain, args.distance_threshold
            )
            _safe_print(
                f"[Selection] Applied heavy-atom distance threshold <= {args.distance_threshold:.2f} A "
                f"({len(allowed_pairs) if allowed_pairs is not None else 0} eligible residue pairs)."
            )

        order_k = int(args.order)
        order_lbl = multi_order_label(order_k)
        t_sel = time.perf_counter()
        selected_df = select_top_n_additive_multis(
            singles_df,
            top_n=args.top_n,
            order=order_k,
            score_col="wt_lora_pred",
            exclude_wt_cys=args.exclude_wt_cys,
            exclude_wt_pro=args.exclude_wt_pro,
            exclude_mut_cys=args.exclude_mut_cys,
            exclude_mut_pro=args.exclude_mut_pro,
            min_seq_sep=args.min_seq_sep,
            allowed_pos_pairs=allowed_pairs,
        )
        if selected_df.empty:
            raise RuntimeError(f"No valid {order_lbl} (order={order_k}) remained after filtering.")

        singles_for_merge = singles_df
        eff_stage2_order = order_k
        if resolved_bb is not None and bb_ref == "wt":
            assert bb_seq_to_pdb is not None

            def _merge_renum_str(renum_s: str) -> Tuple[str, str]:
                toks = []
                for part in str(renum_s).split(":"):
                    p = part.strip()
                    toks.append((p[0].upper(), int(p[1:-1]), p[-1].upper()))
                _, r_m, p_m = combine_with_backbone(toks, resolved_bb, bb_seq_to_pdb)
                return r_m, p_m

            selected_df = selected_df.copy()
            merged_sel = [_merge_renum_str(s) for s in selected_df["mut_type_renumbered"].tolist()]
            selected_df["mut_type_renumbered"] = [x[0] for x in merged_sel]
            selected_df["mut_type_pdb"] = [x[1] for x in merged_sel]
            selected_df["stage1_additive_pred"] = pd.to_numeric(
                selected_df["stage1_additive_pred"], errors="coerce"
            ) + bb_wt_score

            singles_for_merge = singles_df.copy()
            merged_s1 = [_merge_renum_str(s) for s in singles_for_merge["mut_type_renumbered"].tolist()]
            singles_for_merge["mut_type_renumbered"] = [x[0] for x in merged_s1]
            singles_for_merge["mut_type_pdb"] = [x[1] for x in merged_s1]
            singles_for_merge["wt_lora_pred"] = pd.to_numeric(
                singles_for_merge["wt_lora_pred"], errors="coerce"
            ) + bb_wt_score
            eff_stage2_order = order_k + len(resolved_bb.mut_tuples)

        n_singles = len(singles_df)
        s_min = float(selected_df["stage1_additive_pred"].min())
        s_max = float(selected_df["stage1_additive_pred"].max())
        if order_k == 2:
            n_possible_est = n_singles * (n_singles - 1) // 2
            _safe_print(
                f"[Selection] From {n_singles:,} singles (~{n_possible_est:,} raw pairs), selected top {len(selected_df):,} "
                f"additive doubles in {time.perf_counter() - t_sel:.2f}s "
                f"(Stage-1 additive ΔΔG range: [{s_min:+.3f}, {s_max:+.3f}])."
            )
        else:
            _safe_print(
                f"[Selection] From {n_singles:,} singles, selected top {len(selected_df):,} "
                f"additive {order_lbl} (order={order_k}) in {time.perf_counter() - t_sel:.2f}s "
                f"(Stage-1 additive ΔΔG range: [{s_min:+.3f}, {s_max:+.3f}])."
            )

        # Write Stage-2 input CSV pointing to the already-prepped Stage-1 PDB.
        s2_in_cols = ["pdb_file", "code", "chain", "mut_type_pdb"]
        if "mut_type_renumbered" in selected_df.columns:
            s2_in_cols.append("mut_type_renumbered")
        s2_in = selected_df[s2_in_cols].copy()
        s2_in["pdb_file"] = stage1_pdb_used
        s2_in.to_csv(stage2_input_csv, index=False)

        # -------- Stage 2: Dual-view WT+MT rescoring --------
        _safe_print(
            f"[Stage 2/2] Running dual-view (WT+MT) rescoring on {len(selected_df):,} selected {order_lbl}..."
        )
        stage2_cmd = [
            sys.executable, "-u", inference_py,
            "--input_csv", stage2_input_csv,
            "--output_csv", stage2_csv,
            "--skip_additive",
            "--calculate_distances",
            "--skip_fix_noncanonical",
        ] + _common_model_args(args)
        if resolved_bb is not None and bb_ref == "background":
            stage2_cmd.extend(["--backbone_mutation", resolved_bb.seq_str])

        t2 = time.perf_counter()
        if run_inference_fn is not None:
            run_inference_fn(stage2_cmd, work_dir, env, "[Stage 2/2]")
        else:
            _run_inference_stage(stage2_cmd, cwd=work_dir, env=env, stage_label="[Stage 2/2]")
        if not os.path.isfile(stage2_csv):
            raise RuntimeError(f"Stage 2 completed but did not write expected CSV: '{stage2_csv}'.")
        _safe_print(f"[Stage 2/2] Completed in {time.perf_counter() - t2:.1f}s.")

        # -------- Merge, Re-rank, and Save Unified CSV --------
        stage2_df = pd.read_csv(stage2_csv, dtype={"chain": str})
        if (
            eff_stage2_order >= 3
            and "mut_type_pdb" in stage2_df.columns
            and (
                "dist" not in stage2_df.columns
                or pd.to_numeric(stage2_df["dist"], errors="coerce").isna().all()
            )
        ):
            stage2_df["dist"] = compute_multi_min_distances(
                stage1_pdb_used, stage_chain, stage2_df["mut_type_pdb"].tolist()
            )
        unified_df, reranked_doubles = merge_stage1_and_stage2(
            singles_df=singles_for_merge,
            selected_df=selected_df,
            stage2_df=stage2_df,
            original_pdb_file=pdb_abs,
        )
        if str(stage_chain) != str(args.chain):
            unified_df["chain"] = str(args.chain)
            if not reranked_doubles.empty and "chain" in reranked_doubles.columns:
                reranked_doubles["chain"] = str(args.chain)
        if resolved_bb is not None:
            unified_df["backbone_mutation"] = resolved_bb.pdb_str
            unified_df["backbone_ref"] = bb_ref
        unified_df.to_csv(output_csv, index=False)

        _safe_print(
            f"[Done] Wrote unified CSV ({len(singles_df):,} singles + {len(reranked_doubles):,} re-ranked {order_lbl}) "
            f"to '{output_csv}' in {time.perf_counter() - t_total:.1f}s total."
        )
        _print_top_summary(reranked_doubles, max_rows=10, order=order_k)
        return 0
    finally:
        if cleanup_work and os.path.isdir(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
