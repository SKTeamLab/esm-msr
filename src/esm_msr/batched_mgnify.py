"""
Exact-length cross-scaffold batched inference for MGnify / Rocklin short-scaffold benchmarks.

When scoring unmasked MSRModel checkpoints across thousands of short scaffolds (e.g. MGnify's
180,367 scaffolds of length 60-80 aa with median 3 variants each), single-scaffold inference
starves modern GPUs (~15% utilization, ~8h/run). Grouping scaffolds of identical WT sequence
length L within each shard lets both `structure_encoder.encode` and the ESM3 WT/MT forward
passes run at full batch size (B=256, zero padding) while overlapping 6-worker CPU PDB parsing
across shards — giving ~7-10x speedup with numerical equivalence (bf16 GEMM ULP only).
"""
from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from esm.utils.constants import esm3 as C
from esm.utils.structure.protein_chain import ProteinChain

from esm_msr import inference
from esm_msr.models import combine_predictions
from esm_msr.plddt import is_experimental_pdb


def _parse_pdb_chunk(tasks: List[Tuple[str, str]]) -> List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]]:
    """Spawned CPU worker (no CUDA): parse a chunk of single-chain PDBs in one IPC roundtrip."""
    out: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]] = []
    for pdb_path, chain in tasks:
        if isinstance(chain, str) and "," in chain:
            out.append(None)
            continue
        pc = ProteinChain.from_pdb(pdb_path, chain, is_predicted=not is_experimental_pdb(pdb_path))
        coords, plddt, res_idx = pc.to_structure_encoder_inputs()
        out.append((coords.numpy(), plddt.numpy(), res_idx.numpy(), pc.sequence))
    return out


def _safe_batch_size_for_len(seq_len: int, vram_gb: float = 20.0, max_bs: Optional[int] = None) -> int:
    """VRAM- and length-aware cross-scaffold batch size (OOM-free across 20GB A4500, 32GB 5090, 40/80GB H100)."""
    if vram_gb >= 60.0:
        scale = 1.5
    elif vram_gb >= 29.0:
        scale = 1.0
    elif vram_gb >= 18.0:
        scale = 0.5   # 20 GB A4500 / 2g.20gb / 24 GB RTX 6000 -> B=128 at L<=100 (~13-15 GiB peak)
    else:
        scale = 0.25  # 10-16 GB -> B=64 at L<=100

    if seq_len <= 100:
        base = 256
    elif seq_len <= 200:
        base = 128
    elif seq_len <= 350:
        base = 64
    elif seq_len <= 500:
        base = 32
    elif seq_len <= 800:
        base = 16
    elif seq_len <= 1200:
        base = 8
    else:
        base = 4
    cap = max(1, int(base * scale))
    return min(max_bs, cap) if max_bs is not None else cap


def _apply_calibration(model, raw_scores: torch.Tensor, n_mut: torch.Tensor, pass_type: str) -> torch.Tensor:
    if getattr(model, "disable_calibration", False):
        return raw_scores
    if getattr(model, "adapter_mode", "dual") == "fused":
        cal = getattr(model, "calibration_head_fused", None)
        if cal is None:
            return raw_scores
        if pass_type == "mt" and getattr(model, "fused_antisymmetric", False):
            return -cal(-raw_scores, n_mut)
        return cal(raw_scores, n_mut)
    cal = getattr(model, "calibration_head_wt", None) if pass_type == "wt" else getattr(model, "calibration_head_mt", None)
    return cal(raw_scores, n_mut) if cal is not None else raw_scores


def _parse_group_muts(
    input_data: pd.DataFrame,
    wt_seq_str: str,
    vocab: Dict[str, int],
    skip_additive: bool,
) -> Tuple[List[str], List[Tuple[Tuple[str, int, str], ...]]]:
    """Return (row_renum_list, unique_muts_list_including_constituent_singles)."""
    wt_len = len(wt_seq_str)
    renum_col = input_data["mut_type_renumbered"].astype(str).tolist()
    seen = set()
    ordered: List[Tuple[Tuple[str, int, str], ...]] = []
    for renum_str in renum_col:
        muts = []
        valid = True
        for m_str in renum_str.split(":"):
            if len(m_str) < 3:
                valid = False
                break
            w, m = m_str[0], m_str[-1]
            pos = int(m_str[1:-1])
            if pos < 1 or pos > wt_len or m not in vocab or w not in vocab:
                raise IndexError(f"Invalid mutation {m_str} against seq len {wt_len}")
            muts.append((w, pos, m))
        if valid and muts:
            tup = tuple(muts)
            if tup not in seen:
                seen.add(tup)
                ordered.append(tup)
            if not skip_additive and len(tup) > 1:
                for sm in tup:
                    st = (sm,)
                    if st not in seen:
                        seen.add(st)
                        ordered.append(st)
    return renum_col, ordered


def _resolve_mask_pair(
    mask_strategy: Union[str, Dict[str, Optional[str]], None],
) -> Tuple[Optional[str], Optional[str]]:
    if mask_strategy is None:
        return None, None
    if isinstance(mask_strategy, dict):
        mw, mm = mask_strategy.get("wt"), mask_strategy.get("mt")
    else:
        mw = mm = mask_strategy
    if mw == "chain":
        mw = "independent"
    if mm == "chain":
        mm = "independent"
    for ms in (mw, mm):
        if ms not in (None, "independent", "marginal"):
            raise ValueError(f"Unsupported mask_strategy for batched_mgnify: {ms!r}")
    return mw, mm


@torch.no_grad()
def score_mgnify_shard_batched(
    model,
    chunk_groups: List[Tuple[Tuple[str, str, str, str], pd.DataFrame]],
    parsed_pdbs: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]],
    device: torch.device,
    skip_additive: bool = False,
    skip_reverse: bool = False,
    batch_size: Optional[int] = None,
    learned_bs_cap: Optional[Dict[int, int]] = None,
    mask_strategy: Union[str, Dict[str, Optional[str]], None] = None,
) -> pd.DataFrame:
    """Score one shard of MGnify/Rocklin scaffolds with exact-length cross-scaffold GPU batching.

    Produces a DataFrame with exact same rows, order, and prediction columns as running
    `inference.infer_mutants` per scaffold and concatenating.
    """
    n_scaf = len(chunk_groups)
    # Prepare standardized DataFrames once; identify any fallback scaffolds (multi-chain or backbone_mutation)
    std_inputs: List[pd.DataFrame] = []
    by_len: Dict[int, List[int]] = {}
    fallback_indices: List[int] = []

    for i, ((code, _pdb, chain, bb_mut), grp) in enumerate(chunk_groups):
        bb_arg = bb_mut if bb_mut else None
        has_pre_cols = (
            "mut_type_renumbered" in grp.columns
            and "mut_type_pdb" in grp.columns
            and grp["mut_type_renumbered"].notna().all()
            and grp["mut_type_pdb"].notna().all()
        )
        inp = grp if has_pre_cols else inference.standardize_input_df(grp, backbone_mutation=bb_arg, quiet=True)
        std_inputs.append(inp)
        if parsed_pdbs[i] is None or bb_arg is not None:
            fallback_indices.append(i)
        else:
            L = len(parsed_pdbs[i][3])
            by_len.setdefault(L, []).append(i)

    # Per-scaffold prediction map: mut_str -> (wt_pred, mt_pred, combined_pred)
    scaf_preds: List[Optional[Dict[str, Tuple[float, float, float]]]] = [None] * n_scaf
    fallback_merged: Dict[int, pd.DataFrame] = {}

    for i in fallback_indices:
        (code, _pdb, _chain, bb_mut), grp = chunk_groups[i]
        bb_arg = bb_mut if bb_mut else None
        pred_df = inference.infer_mutants(
            model=model,
            df=std_inputs[i],
            batch_size=min(batch_size or 64, 64),
            backbone_mutation=bb_arg,
            quiet=True,
            optimize_wt_pass=True,
            skip_additive=skip_additive,
            skip_reverse=skip_reverse,
            mask_strategy=mask_strategy,
        )
        extra_cols = [c for c in pred_df.columns if c not in grp.columns]
        fallback_merged[i] = pd.concat([grp.reset_index(drop=True), pred_df[extra_cols].reset_index(drop=True)], axis=1)

    is_dual = getattr(model, "adapter_mode", "dual") == "dual"
    active_wt = model.peft_wt if is_dual else model.peft_fused
    active_mt = model.peft_mt if is_dual else model.peft_fused
    is_antisym = bool(getattr(model, "mlp_antisym_diff", False))
    is_seq_only = bool(getattr(model, "sequence_only", False))
    need_mt_pass = (not skip_reverse) and (not getattr(model, "freeze_backbone", False) or is_antisym)
    epi_w = float(getattr(model, "epistasis_weight", 0.5))
    vocab = model.vocab
    mask_wt, mask_mt = _resolve_mask_pair(mask_strategy)
    mask_token_id = int(C.SEQUENCE_MASK_TOKEN)

    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 20.0
    )
    if learned_bs_cap is None:
        learned_bs_cap = {}

    for L, idxs in by_len.items():
        m = len(idxs)
        bs = _safe_batch_size_for_len(L + 2, vram_gb=vram_gb, max_bs=batch_size)
        if L in learned_bs_cap:
            bs = min(bs, learned_bs_cap[L])

        # 1. Batched structure_encoder.encode for all m scaffolds of exact length L
        if is_seq_only:
            coords_all = None
            struct_toks_all = None
            plddt_all = None
        else:
            coords_np = np.concatenate([parsed_pdbs[i][0] for i in idxs], axis=0)  # [m, L, 37, 3]
            plddt_np = np.concatenate([parsed_pdbs[i][1] for i in idxs], axis=0)   # [m, L]
            ridx_np = np.concatenate([parsed_pdbs[i][2] for i in idxs], axis=0)    # [m, L]

            struct_parts = []
            enc_bs = min(bs, 256)
            for st in range(0, m, enc_bs):
                en = min(st + enc_bs, m)
                c_enc = torch.from_numpy(coords_np[st:en]).to(device, dtype=torch.float32)
                r_enc = torch.from_numpy(ridx_np[st:en]).to(device)
                _, st_tok = model.structure_encoder.encode(c_enc, residue_index=r_enc)
                struct_parts.append(st_tok)
                del c_enc, r_enc
            struct_toks_all = torch.cat(struct_parts, dim=0)
            struct_toks_all = F.pad(struct_toks_all, (1, 1), value=C.STRUCTURE_PAD_TOKEN)
            struct_toks_all[:, 0] = C.STRUCTURE_BOS_TOKEN
            struct_toks_all[:, -1] = C.STRUCTURE_EOS_TOKEN

            coords_all = F.pad(
                torch.from_numpy(coords_np).to(device, dtype=model.dtype),
                (0, 0, 0, 0, 1, 1),
                value=torch.inf,
            )
            plddt_all = F.pad(
                torch.from_numpy(plddt_np).to(device, dtype=torch.float32),
                (1, 1),
                value=0.0,
            )

        # 2. Tokenize WT sequences & parse unique mutations per scaffold
        wt_toks_list: List[List[int]] = []
        scaf_muts: List[List[Tuple[Tuple[str, int, str], ...]]] = []
        scaf_mut_strs: List[List[str]] = []
        for orig_i in idxs:
            wt_seq_str = parsed_pdbs[orig_i][3]
            wt_toks_list.append(model.sequence_tokenizer.encode(wt_seq_str))
            _, muts_list = _parse_group_muts(std_inputs[orig_i], wt_seq_str, vocab, skip_additive)
            scaf_muts.append(muts_list)
            scaf_mut_strs.append([":".join(f"{w}{p}{mt}" for (w, p, mt) in tup) for tup in muts_list])

        def _run_masked_states(
            reqs: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], Set[int]],
            active_model,
            pass_type: str,
            _coords=coords_all,
            _struct_toks=struct_toks_all,
            _plddt=plddt_all,
        ) -> Dict[Tuple[int, Tuple[Tuple[int, int], ...]], Dict[int, torch.Tensor]]:
            cache: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], Dict[int, torch.Tensor]] = {}
            if not reqs:
                return cache
            items = list(reqs.items())
            n_items = len(items)
            c_bs = bs
            s_i = 0
            while s_i < n_items:
                e_i = min(s_i + c_bs, n_items)
                batch_items = items[s_i:e_i]
                try:
                    s_idx_list = [k[0] for (k, _ps) in batch_items]
                    seqs_list = []
                    for (lk, sk), _ps in batch_items:
                        toks = list(wt_toks_list[lk])
                        for p_ov, tok_ov in sk:
                            toks[p_ov] = tok_ov
                        seqs_list.append(toks)
                    s_idx_t = torch.tensor(s_idx_list, dtype=torch.long, device=device)
                    seq_t = torch.tensor(seqs_list, dtype=torch.long, device=device)
                    c_b = None if _coords is None else _coords[s_idx_t]
                    st_b = None if _struct_toks is None else _struct_toks[s_idx_t]
                    p_b = None if _plddt is None else _plddt[s_idx_t]
                    with inference._dtype_autocast(model, device):
                        out_m = model._get_esm3_outputs(seq_t, c_b, st_b, p_b, active_model=active_model)
                    logits_m = model._logits_from_esm3_output(out_m, pass_type)  # [curr_b, L+2, V]
                    for j_loc, (key_k, needed_pos) in enumerate(batch_items):
                        pmap: Dict[int, torch.Tensor] = {}
                        for p_req in needed_pos:
                            pmap[p_req] = logits_m[j_loc, p_req, :].detach().float().cpu()
                        cache[key_k] = pmap
                    del s_idx_t, seq_t, out_m, logits_m
                    s_i = e_i
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if c_bs <= 1:
                        raise
                    c_bs = max(1, c_bs // 2)
                    learned_bs_cap[L] = min(learned_bs_cap.get(L, c_bs), c_bs)
                    print(f"    [OOM fallback masked-{pass_type}] L={L}: reducing batch_size -> {c_bs} (persisted)", flush=True)
            return cache

        # 3. Batched WT forward pass across all m scaffolds of exact length L
        #    We score all unique muts immediately per chunk so we never hold all [m, L, 64] logits in VRAM!
        wt_raw_per_scaf: List[torch.Tensor] = [torch.empty(0)] * m
        n_mut_per_scaf: List[torch.Tensor] = [torch.empty(0)] * m
        wt_cache: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], Dict[int, torch.Tensor]] = {}

        if mask_wt is None:
            cur_bs = bs
            st = 0
            while st < m:
                en = min(st + cur_bs, m)
                try:
                    seq_t = torch.tensor(wt_toks_list[st:en], dtype=torch.long, device=device)
                    c_b = None if coords_all is None else coords_all[st:en]
                    s_b = None if struct_toks_all is None else struct_toks_all[st:en]
                    p_b = None if plddt_all is None else plddt_all[st:en]
                    with inference._dtype_autocast(model, device):
                        out_wt = model._get_esm3_outputs(seq_t, c_b, s_b, p_b, active_model=active_wt)
                    # Outside autocast to match inference.py:368 exact fp32 head precision!
                    logits_wt = model._logits_from_esm3_output(out_wt, "wt")  # [curr_b, L+2, V or 1]

                    # Gather WT raw sums for every unique mutation of scaffolds st..en
                    for loc_j in range(en - st):
                        loc_k = st + loc_j
                        muts_list = scaf_muts[loc_k]
                        n_u = len(muts_list)
                        if n_u == 0:
                            wt_raw_per_scaf[loc_k] = torch.empty(0, dtype=torch.float32, device=device)
                            n_mut_per_scaf[loc_k] = torch.empty(0, dtype=torch.long, device=device)
                            continue
                        flat_u, flat_p, flat_w, flat_m = [], [], [], []
                        counts = []
                        for u_i, tup in enumerate(muts_list):
                            counts.append(len(tup))
                            for (w, p, mt) in tup:
                                flat_u.append(u_i)
                                flat_p.append(p)
                                flat_w.append(vocab[w])
                                flat_m.append(vocab[mt])
                        u_t = torch.tensor(flat_u, dtype=torch.long, device=device)
                        p_t = torch.tensor(flat_p, dtype=torch.long, device=device)
                        if is_antisym:
                            vals = -logits_wt[loc_j, p_t, 0]
                        else:
                            w_t = torch.tensor(flat_w, dtype=torch.long, device=device)
                            m_t = torch.tensor(flat_m, dtype=torch.long, device=device)
                            vals = logits_wt[loc_j, p_t, m_t] - logits_wt[loc_j, p_t, w_t]
                        sums = torch.zeros(n_u, dtype=torch.float32, device=device)
                        sums.scatter_add_(0, u_t, vals)
                        wt_raw_per_scaf[loc_k] = sums
                        n_mut_per_scaf[loc_k] = torch.tensor(counts, dtype=torch.long, device=device)

                    del seq_t, out_wt, logits_wt
                    st = en
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    learned_bs_cap[L] = min(learned_bs_cap.get(L, cur_bs), cur_bs)
                    print(f"    [OOM fallback WT] L={L}: reducing batch_size -> {cur_bs} (persisted)", flush=True)
        else:
            wt_reqs: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], Set[int]] = {}
            wt_site_refs: List[List[List[Tuple[Tuple[int, Tuple[Tuple[int, int], ...]], int, int, int]]]] = []
            for loc_k in range(m):
                scaf_refs = []
                counts = []
                for tup in scaf_muts[loc_k]:
                    counts.append(len(tup))
                    if mask_wt == "marginal":
                        sk_all = tuple(sorted((p, mask_token_id) for (_w, p, _mt) in tup))
                    else:
                        sk_all = None
                    u_refs = []
                    for (w, p, mt) in tup:
                        sk = ((p, mask_token_id),) if mask_wt == "independent" else sk_all
                        key_k = (loc_k, sk)
                        wt_reqs.setdefault(key_k, set()).add(p)
                        u_refs.append((key_k, p, vocab[w], vocab[mt]))
                    scaf_refs.append(u_refs)
                wt_site_refs.append(scaf_refs)
                n_mut_per_scaf[loc_k] = torch.tensor(counts, dtype=torch.long, device=device)

            wt_cache = _run_masked_states(wt_reqs, active_wt, "wt")
            for loc_k in range(m):
                n_u = len(scaf_muts[loc_k])
                if n_u == 0:
                    wt_raw_per_scaf[loc_k] = torch.empty(0, dtype=torch.float32, device=device)
                    continue
                vals_u = []
                for u_refs in wt_site_refs[loc_k]:
                    s_val = 0.0
                    for (key_k, p, w_id, m_id) in u_refs:
                        lv = wt_cache[key_k][p]
                        s_val += float(lv[m_id] - lv[w_id])
                    vals_u.append(s_val)
                wt_raw_per_scaf[loc_k] = torch.tensor(vals_u, dtype=torch.float32, device=device)

        # Calibrate all WT predictions
        wt_cal_per_scaf = [
            _apply_calibration(model, wt_raw_per_scaf[k], n_mut_per_scaf[k], "wt") if wt_raw_per_scaf[k].numel() else wt_raw_per_scaf[k]
            for k in range(m)
        ]

        # 4. Batched MT forward pass across ALL unique mutants of ALL m scaffolds of exact length L
        if need_mt_pass and mask_mt is None:
            flat_scaf_k: List[int] = []
            flat_mut_u: List[int] = []
            flat_mt_seqs: List[List[int]] = []
            flat_sites: List[List[Tuple[int, int, int]]] = []  # [(pos, wt_id, mt_id), ...]

            for loc_k in range(m):
                wt_toks = wt_toks_list[loc_k]
                for u_i, tup in enumerate(scaf_muts[loc_k]):
                    mt_toks = list(wt_toks)
                    sites = []
                    for (w, p, mt) in tup:
                        m_id = vocab[mt]
                        w_id = vocab[w]
                        mt_toks[p] = m_id
                        sites.append((p, w_id, m_id))
                    flat_scaf_k.append(loc_k)
                    flat_mut_u.append(u_i)
                    flat_mt_seqs.append(mt_toks)
                    flat_sites.append(sites)

            n_mt_items = len(flat_mt_seqs)
            mt_raw_flat = torch.empty(n_mt_items, dtype=torch.float32, device=device)

            cur_bs = bs
            st = 0
            while st < n_mt_items:
                en = min(st + cur_bs, n_mt_items)
                curr_b = en - st
                try:
                    s_idx_t = torch.tensor(flat_scaf_k[st:en], dtype=torch.long, device=device)
                    seq_t = torch.tensor(flat_mt_seqs[st:en], dtype=torch.long, device=device)
                    c_b = None if coords_all is None else coords_all[s_idx_t]
                    st_b = None if struct_toks_all is None else struct_toks_all[s_idx_t]
                    p_b = None if plddt_all is None else plddt_all[s_idx_t]

                    fb, fp, fw, fm = [], [], [], []
                    for j_loc in range(curr_b):
                        for (p, w_id, m_id) in flat_sites[st + j_loc]:
                            fb.append(j_loc)
                            fp.append(p)
                            fw.append(w_id)
                            fm.append(m_id)
                    b_t = torch.tensor(fb, dtype=torch.long, device=device)
                    p_t = torch.tensor(fp, dtype=torch.long, device=device)

                    with inference._dtype_autocast(model, device):
                        out_mt = model._get_esm3_outputs(seq_t, c_b, st_b, p_b, active_model=active_mt)
                    logits_mt = model._logits_from_esm3_output(out_mt, "mt")

                    if is_antisym:
                        vals = logits_mt[b_t, p_t, 0]
                    else:
                        w_t = torch.tensor(fw, dtype=torch.long, device=device)
                        m_t = torch.tensor(fm, dtype=torch.long, device=device)
                        # Exact match to models.py:1093-1094: -(wt_logits - mt_logits)
                        vals = -(logits_mt[b_t, p_t, w_t] - logits_mt[b_t, p_t, m_t])

                    chunk_sums = torch.zeros(curr_b, dtype=torch.float32, device=device)
                    chunk_sums.scatter_add_(0, b_t, vals)
                    mt_raw_flat[st:en] = chunk_sums

                    del s_idx_t, seq_t, out_mt, logits_mt, b_t, p_t, vals, chunk_sums
                    st = en
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    learned_bs_cap[L] = min(learned_bs_cap.get(L, cur_bs), cur_bs)
                    print(f"    [OOM fallback MT] L={L}: reducing batch_size -> {cur_bs} (persisted)", flush=True)

            # Slice back per scaffold and calibrate
            cursor = 0
            mt_cal_per_scaf = []
            for loc_k in range(m):
                n_u = len(scaf_muts[loc_k])
                raw_k = mt_raw_flat[cursor : cursor + n_u]
                cursor += n_u
                mt_cal_per_scaf.append(
                    _apply_calibration(model, raw_k, n_mut_per_scaf[loc_k], "mt") if n_u else raw_k
                )
        elif need_mt_pass:
            mt_reqs: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], Set[int]] = {}
            mt_site_refs: List[List[List[Tuple[Tuple[int, Tuple[Tuple[int, int], ...]], int, int, int]]]] = []
            for loc_k in range(m):
                scaf_refs = []
                for tup in scaf_muts[loc_k]:
                    if mask_mt == "marginal":
                        sk_all = tuple(sorted((p, mask_token_id) for (_w, p, _mt) in tup))
                    else:
                        sk_all = None
                    u_refs = []
                    for (w, p, mt) in tup:
                        if mask_mt == "independent":
                            ov = {p2: vocab[m2] for (_w2, p2, m2) in tup}
                            ov[p] = mask_token_id
                            sk = tuple(sorted(ov.items()))
                        else:
                            sk = sk_all
                        key_k = (loc_k, sk)
                        mt_reqs.setdefault(key_k, set()).add(p)
                        u_refs.append((key_k, p, vocab[w], vocab[mt]))
                    scaf_refs.append(u_refs)
                mt_site_refs.append(scaf_refs)

            if (not is_dual) and (mask_wt is not None):
                # Fused adapter: reuse wt_cache states verbatim (100% hit on single mutants!)
                missing_mt = {
                    k: poses
                    for k, poses in mt_reqs.items()
                    if k not in wt_cache or not poses.issubset(wt_cache[k].keys())
                }
                mt_cache = wt_cache
                if missing_mt:
                    extra_cache = _run_masked_states(missing_mt, active_mt, "mt")
                    for k, pmap in extra_cache.items():
                        mt_cache.setdefault(k, {}).update(pmap)
            else:
                mt_cache = _run_masked_states(mt_reqs, active_mt, "mt")

            mt_cal_per_scaf = []
            for loc_k in range(m):
                n_u = len(scaf_muts[loc_k])
                if n_u == 0:
                    mt_cal_per_scaf.append(torch.empty(0, dtype=torch.float32, device=device))
                    continue
                vals_u = []
                for u_refs in mt_site_refs[loc_k]:
                    s_val = 0.0
                    for (key_k, p, w_id, m_id) in u_refs:
                        lv = mt_cache[key_k][p]
                        s_val += float(lv[m_id] - lv[w_id])
                    vals_u.append(s_val)
                raw_k = torch.tensor(vals_u, dtype=torch.float32, device=device)
                mt_cal_per_scaf.append(_apply_calibration(model, raw_k, n_mut_per_scaf[loc_k], "mt"))
        else:
            mt_cal_per_scaf = [t.clone() for t in wt_cal_per_scaf]

        # 5. Combine & materialize CPU dicts for each scaffold in bucket L
        for loc_k, orig_i in enumerate(idxs):
            wt_t = wt_cal_per_scaf[loc_k]
            mt_t = mt_cal_per_scaf[loc_k]
            if skip_reverse:
                mt_vals = [float("nan")] * len(scaf_mut_strs[loc_k])
                comb_vals = [float("nan")] * len(scaf_mut_strs[loc_k])
            else:
                comb_t = (mt_t + wt_t) if is_antisym else combine_predictions(wt_t, mt_t, epistasis_weight=epi_w)
                mt_vals = mt_t.cpu().tolist()
                comb_vals = comb_t.cpu().tolist()
            wt_vals = wt_t.cpu().tolist()
            scaf_preds[orig_i] = {
                ms: (wt_vals[u], mt_vals[u], comb_vals[u])
                for u, ms in enumerate(scaf_mut_strs[loc_k])
            }

        del coords_all, struct_toks_all, plddt_all

    # 6. Vectorized shard DataFrame assembly (avoids 2,000 tiny DataFrame creations!)
    if not fallback_indices:
        shard_base = pd.concat([grp for _, grp in chunk_groups], axis=0, ignore_index=True)
        n_rows = len(shard_base)
        wt_v = np.empty(n_rows, dtype=np.float64)
        mt_v = np.empty(n_rows, dtype=np.float64)
        cb_v = np.empty(n_rows, dtype=np.float64)
        cb_dddg_v = np.empty(n_rows, dtype=np.float64)
        epi_v = np.empty(n_rows, dtype=np.float64)
        mt_dddg_v = np.empty(n_rows, dtype=np.float64)
        wt_add_v = np.full(n_rows, np.nan, dtype=np.float64)
        wt_dddg_v = np.full(n_rows, np.nan, dtype=np.float64)
        mt_add_v = np.full(n_rows, np.nan, dtype=np.float64)
        cb_add_v = np.full(n_rows, np.nan, dtype=np.float64)

        has_any_multi_add = False
        row_cursor = 0
        for i in range(n_scaf):
            pmap = scaf_preds[i]
            renums = std_inputs[i]["mut_type_renumbered"].astype(str).tolist()
            for ms in renums:
                w_tot, m_tot, c_tot = pmap[ms]
                wt_v[row_cursor] = w_tot
                mt_v[row_cursor] = m_tot
                cb_v[row_cursor] = c_tot
                if skip_additive or ":" not in ms:
                    is_m = ":" in ms
                    epi_tot = (c_tot - w_tot) if is_m else 0.0
                    mt_d = (m_tot - w_tot) if is_m else 0.0
                    cb_dddg_v[row_cursor] = epi_tot
                    epi_v[row_cursor] = epi_tot
                    mt_dddg_v[row_cursor] = mt_d
                else:
                    has_any_multi_add = True
                    parts = ms.split(":")
                    w_a = m_a = c_a = 0.0
                    for sp in parts:
                        sw, sm, sc = pmap[sp]
                        w_a += sw
                        m_a += sm
                        c_a += sc
                    wt_add_v[row_cursor] = w_a
                    wt_dddg_v[row_cursor] = w_tot - w_a
                    mt_add_v[row_cursor] = m_a
                    mt_dddg_v[row_cursor] = m_tot - w_tot
                    cb_add_v[row_cursor] = c_a
                    cb_dddg_v[row_cursor] = c_tot - c_a
                    epi_v[row_cursor] = c_tot - w_tot
                row_cursor += 1
        assert row_cursor == n_rows

        shard_base["wt_lora_pred"] = wt_v
        if not skip_reverse:
            shard_base["mt_lora_pred"] = mt_v
            shard_base["combined_pred"] = cb_v
            shard_base["combined_dddg_pred"] = cb_dddg_v
            shard_base["epi_pred"] = epi_v
            shard_base["mt_lora_dddg_pred"] = mt_dddg_v
        if has_any_multi_add:
            shard_base["wt_lora_pred_additive"] = wt_add_v
            shard_base["wt_lora_dddg_pred"] = wt_dddg_v
            if not skip_reverse:
                shard_base["mt_lora_pred_additive"] = mt_add_v
                shard_base["combined_pred_additive"] = cb_add_v
        return shard_base

    # Mixed fallback + batched assembly preserving exact scaffold order
    parts_df = []
    for i in range(n_scaf):
        if i in fallback_merged:
            parts_df.append(fallback_merged[i])
            continue
        _, grp = chunk_groups[i]
        pmap = scaf_preds[i]
        renums = std_inputs[i]["mut_type_renumbered"].astype(str).tolist()
        g_out = grp.reset_index(drop=True).copy()
        rows_extra = []
        for ms in renums:
            w_tot, m_tot, c_tot = pmap[ms]
            if skip_additive or ":" not in ms:
                is_m = ":" in ms
                e_t = (c_tot - w_tot) if is_m else 0.0
                rows_extra.append({
                    "wt_lora_pred": w_tot, "mt_lora_pred": m_tot, "combined_pred": c_tot,
                    "combined_dddg_pred": e_t, "epi_pred": e_t, "mt_lora_dddg_pred": (m_tot - w_tot) if is_m else 0.0,
                })
            else:
                pts = ms.split(":")
                w_a = sum(pmap[p][0] for p in pts)
                m_a = sum(pmap[p][1] for p in pts)
                c_a = sum(pmap[p][2] for p in pts)
                rows_extra.append({
                    "wt_lora_pred_additive": w_a, "wt_lora_dddg_pred": w_tot - w_a, "wt_lora_pred": w_tot,
                    "mt_lora_pred_additive": m_a, "mt_lora_dddg_pred": m_tot - w_tot, "mt_lora_pred": m_tot,
                    "combined_pred_additive": c_a, "combined_dddg_pred": c_tot - c_a, "combined_pred": c_tot,
                    "epi_pred": c_tot - w_tot,
                })
        ex_df = pd.DataFrame(rows_extra).dropna(how="all", axis=1)
        parts_df.append(pd.concat([g_out, ex_df], axis=1))
    return pd.concat(parts_df, axis=0, ignore_index=True)


def run_mgnify_shards_batched(
    model,
    grouped: List[Tuple[Tuple[str, str, str, str], pd.DataFrame]],
    shards_out: Path,
    shard_size: int,
    skip_additive: bool,
    skip_reverse: bool,
    batch_size: Optional[int] = None,
    num_pdb_workers: int = 6,
    mask_strategy: Union[str, Dict[str, Optional[str]], None] = None,
) -> List[Path]:
    """Process all pending MGnify/Rocklin shards using overlapped CPU PDB prefetch + cross-scaffold GPU batching."""
    n_scaffolds = len(grouped)
    n_shards = (n_scaffolds + shard_size - 1) // shard_size
    shard_paths = [shards_out / f"shard_{i:05d}.csv" for i in range(n_shards)]
    pending = [i for i, p in enumerate(shard_paths) if not p.is_file()]
    if not pending:
        return shard_paths

    device = next(model.parameters()).device
    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 20.0
    )
    eff_bs_70 = _safe_batch_size_for_len(72, vram_gb=vram_gb, max_bs=batch_size)
    mw, mm = _resolve_mask_pair(mask_strategy)
    mask_desc = "unmasked" if (mw is None and mm is None) else f"wt={mw},mt={mm}"
    learned_bs_cap: Dict[int, int] = {}
    print(
        f"[MGNIFY-BATCHED] Running {len(pending)}/{n_shards} pending shards "
        f"({mask_desc}, VRAM={vram_gb:.1f} GiB -> B={eff_bs_70} at L<=100, {num_pdb_workers} CPU PDB workers)...",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=num_pdb_workers, mp_context=ctx) as pool:
        def _submit_parse(s_idx: int):
            s_start = s_idx * shard_size
            chunk = grouped[s_start : s_start + shard_size]
            tasks = [(pdb, chain) for ((_code, pdb, chain, _bb), _grp) in chunk]
            sub_chunks = [tasks[k : k + 64] for k in range(0, len(tasks), 64)]
            futs = [pool.submit(_parse_pdb_chunk, sc) for sc in sub_chunks]
            return chunk, futs

        cur_chunk, cur_futs = _submit_parse(pending[0])
        for pos, s_idx in enumerate(pending):
            t0 = time.time()
            parsed_pdbs = [item for f in cur_futs for item in f.result()]
            t_io = time.time() - t0

            if pos + 1 < len(pending):
                next_chunk, next_futs = _submit_parse(pending[pos + 1])
            else:
                next_chunk, next_futs = None, None

            t_g0 = time.time()
            shard_df = score_mgnify_shard_batched(
                model=model,
                chunk_groups=cur_chunk,
                parsed_pdbs=parsed_pdbs,
                device=device,
                skip_additive=skip_additive,
                skip_reverse=skip_reverse,
                batch_size=batch_size,
                learned_bs_cap=learned_bs_cap,
                mask_strategy=mask_strategy,
            )
            shard_csv = shard_paths[s_idx]
            tmp_shard = shard_csv.with_name(shard_csv.name + ".tmp")
            shard_df.to_csv(tmp_shard, index=False)
            tmp_shard.replace(shard_csv)
            t_gpu = time.time() - t_g0

            print(
                f"  [MGNIFY-BATCHED] shard {s_idx}/{n_shards - 1} ({len(cur_chunk)} scaffolds, "
                f"{len(shard_df):,} rows) in {time.time() - t0:.1f}s (pdb_wait={t_io:.1f}s, gpu+csv={t_gpu:.1f}s)",
                flush=True,
            )
            del shard_df, parsed_pdbs
            cur_chunk, cur_futs = next_chunk, next_futs

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return shard_paths
