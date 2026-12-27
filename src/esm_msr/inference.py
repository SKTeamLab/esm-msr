"""Unified inference pipeline and CLI for ESM-MSR mutational stability prediction.

Provides checkpoint hyperparameter parsing (:func:`parse_hparams_to_lora_config`),
PDB/mmCIF structure preparation (:func:`preprocess_structure`), single-structure
batched variant scoring (:func:`infer_mutants`), and a standalone CLI entrypoint.
"""
import contextlib
import logging
import time
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import json
import argparse
from typing import Optional, Union
import shutil
from tqdm import tqdm
from pathlib import Path

from esm.utils.structure.protein_chain import ProteinChain
try:
    from esm.utils.structure.protein_complex import ProteinComplex
except ImportError:
    ProteinComplex = None
from esm.utils.constants import esm3 as C

# Import structural data handling and prep logic from preprocess
from esm_msr.config import (
    BACKBONE_CHOICES,
    BACKBONE_WEIGHT_RELPATH,
    DEFAULT_BACKBONE,
    is_esmc_backbone,
    resolve_backbone,
)
from esm_msr.downloads import is_complete_esmc_6b_dir, resolve_checkpoint_spec
from esm_msr.plddt import is_experimental_pdb, plddt_mode_from_hparams, resolve_plddt_mode
from esm_msr.preprocess import (
    convert_mmcif_to_pdb,
    download_pdb,
    fix_noncanonical_residues,
    is_mmcif_path,
    repair_pdb,
    renumber_pdb,
    generate_screening_df,
    standardize_input_df
)


def build_zeroshot_lora_config(seed: int = 42) -> dict:
    """Return a minimal zero-delta dual-adapter LoRA config for pure zero-shot scoring."""
    cfg = {
        "lora_rank": 1,
        "lora_alpha": 0.0,
        "lora_dropout": 0.0,
        "target_mode": "baseline",
        "use_dora": False,
        "incl_structure_encoder": False,
        "last_n_layers": 1,
        "incl_sequence_head": False,
        "unfreeze_layernorms": False,
    }
    return {"wt_config": dict(cfg), "mt_config": dict(cfg), "seed": int(seed)}


def apply_lora_alpha_overrides(
    wt_config: dict,
    mt_config: dict,
    *,
    sigma: float = 1.0,
    lora_alpha_wt: Optional[float] = None,
    lora_alpha_mt: Optional[float] = None,
) -> tuple[float, float]:
    """Scale WT/MT ``lora_alpha`` by tied ``sigma`` or apply direct per-head ``lora_alpha_{wt,mt}`` overrides."""
    if float(sigma) < 0:
        raise AssertionError(f"sigma must be non-negative. Got: {sigma}")
    if lora_alpha_wt is not None and float(lora_alpha_wt) < 0:
        raise AssertionError(f"lora_alpha_wt must be non-negative. Got: {lora_alpha_wt}")
    if lora_alpha_mt is not None and float(lora_alpha_mt) < 0:
        raise AssertionError(f"lora_alpha_mt must be non-negative. Got: {lora_alpha_mt}")

    eff_wt = (
        round(float(lora_alpha_wt), 3)
        if lora_alpha_wt is not None
        else round(float(wt_config.get('lora_alpha', 4)) * float(sigma), 3)
    )
    eff_mt = (
        round(float(lora_alpha_mt), 3)
        if lora_alpha_mt is not None
        else round(float(mt_config.get('lora_alpha', 16)) * float(sigma), 3)
    )
    wt_config['lora_alpha'] = eff_wt
    mt_config['lora_alpha'] = eff_mt
    return eff_wt, eff_mt


def resolve_effective_mask_strategy(
    ckpt_mask_strategy,
    *,
    mask_strategy: Optional[str] = None,
    mask_strategy_wt: Optional[str] = None,
    mask_strategy_mt: Optional[str] = None,
    zero_shot: bool = False,
):
    """Resolve effective WT/MT mask strategy with precedence: per-head flag > symmetric flag > zero-shot default > checkpoint."""
    def _norm(val):
        if val is None:
            return None
        s = str(val).strip().lower()
        return None if s in ('', 'none') else s

    if isinstance(ckpt_mask_strategy, dict):
        base_wt = _norm(ckpt_mask_strategy.get('wt'))
        base_mt = _norm(ckpt_mask_strategy.get('mt'))
    else:
        base_wt = base_mt = _norm(ckpt_mask_strategy)

    if zero_shot:
        base_wt = base_mt = 'independent'

    if mask_strategy is not None:
        sym = _norm(mask_strategy)
        m_wt = sym
        m_mt = sym
    else:
        m_wt = base_wt
        m_mt = base_mt

    if mask_strategy_wt is not None:
        m_wt = _norm(mask_strategy_wt)
    if mask_strategy_mt is not None:
        m_mt = _norm(mask_strategy_mt)

    return m_wt if m_wt == m_mt else {'wt': m_wt, 'mt': m_mt}


def parse_hparams_to_lora_config(
    hparams_path: str,
    sigma: float = 1.0,
    lora_alpha_wt: Optional[float] = None,
    lora_alpha_mt: Optional[float] = None,
) -> dict:
    """
    Parses a PyTorch Lightning hparams.yaml file to extract LoRA configuration.
    Raises AssertionErrors for clear, non-silent failure conditions.
    Warns if expected hyperparameters are missing from the configuration.
    Multiplies lora_alpha by tied ``sigma``, or applies direct per-head ``lora_alpha_wt`` / ``lora_alpha_mt`` overrides.
    """
    if sigma < 0:
        raise AssertionError(f"sigma must be non-negative. Got: {sigma}")
    if lora_alpha_wt is not None and float(lora_alpha_wt) < 0:
        raise AssertionError(f"lora_alpha_wt must be non-negative. Got: {lora_alpha_wt}")
    if lora_alpha_mt is not None and float(lora_alpha_mt) < 0:
        raise AssertionError(f"lora_alpha_mt must be non-negative. Got: {lora_alpha_mt}")

    if not os.path.isfile(hparams_path):
        raise AssertionError(f"hparams file not found at: {hparams_path}")
        
    try:
        import yaml
    except ImportError:
        raise AssertionError("The 'pyyaml' package is required to parse hparams.yaml. Please install it using 'pip install pyyaml'.")

    try:
        with open(hparams_path, 'r') as f:
            hparams = yaml.safe_load(f)
    except Exception as e:
        raise AssertionError(f"Failed to parse YAML file at {hparams_path}: {e}")
        
    if not isinstance(hparams, dict):
        raise AssertionError(f"Expected hparams.yaml to contain a dictionary, but got {type(hparams)}")

    default_wt = {
        'lora_rank': 2,
        'lora_alpha': 4,
        'lora_dropout': 0.1,
        'target_mode': 'expanded',
        'last_n_layers': 0,
        'use_dora': False,
        'incl_structure_encoder': False,
        'incl_sequence_head': True,
        'unfreeze_layernorms': False,
    }

    default_mt = {
        'lora_rank': 16,
        'lora_alpha': 16,
        'lora_dropout': 0.1,
        'target_mode': 'expanded',
        'last_n_layers': 0,
        'use_dora': False,
        'incl_structure_encoder': False,
        'incl_sequence_head': True,
        'unfreeze_layernorms': False,
    }

    for key in ('lora_rank', 'lora_alpha', 'lora_dropout'):
        if key + '_wt' not in hparams:
            logging.warning(f"Expected base parameter '{key}_wt' missing from hparams. Defaulting to {default_wt[key]}.")
        if key + '_mt' not in hparams:
            logging.warning(f"Expected base parameter '{key}_mt' missing from hparams. Defaulting to {default_mt[key]}.")


    wt_config = {
        'lora_rank': hparams.get('lora_rank_wt', default_wt['lora_rank']),
        'lora_alpha': hparams.get('lora_alpha_wt', default_wt['lora_alpha']),
        'lora_dropout': hparams.get('lora_dropout_wt', default_wt['lora_dropout']),
        'target_mode': hparams.get('target_mode_wt', default_wt['target_mode']),
        'last_n_layers': hparams.get('last_n_layers_wt', default_wt['last_n_layers']),
        'use_dora': hparams.get('use_dora_wt', default_wt['use_dora']),
        'incl_structure_encoder': hparams.get('incl_structure_encoder_wt', default_wt['incl_structure_encoder']),
        'incl_sequence_head': hparams.get('incl_sequence_head_wt', default_wt['incl_sequence_head']),
        'unfreeze_layernorms': hparams.get('unfreeze_layernorms_wt', default_wt['unfreeze_layernorms']),
    }

    mt_config = {
        'lora_rank': hparams.get('lora_rank_mt', default_mt['lora_rank']),
        'lora_alpha': hparams.get('lora_alpha_mt', default_mt['lora_alpha']),
        'lora_dropout': hparams.get('lora_dropout_mt', default_mt['lora_dropout']),
        'target_mode': hparams.get('target_mode_mt', default_mt['target_mode']),
        'last_n_layers': hparams.get('last_n_layers_mt', default_mt['last_n_layers']),
        'use_dora': hparams.get('use_dora_mt', default_mt['use_dora']),
        'incl_structure_encoder': hparams.get('incl_structure_encoder_mt', default_mt['incl_structure_encoder']),
        'incl_sequence_head': hparams.get('incl_sequence_head_mt', default_mt['incl_sequence_head']),
        'unfreeze_layernorms': hparams.get('unfreeze_layernorms_mt', default_mt['unfreeze_layernorms']),
    }
    apply_lora_alpha_overrides(
        wt_config,
        mt_config,
        sigma=sigma,
        lora_alpha_wt=lora_alpha_wt,
        lora_alpha_mt=lora_alpha_mt,
    )

    m_wt = hparams.get('mask_strategy_wt', hparams.get('mask_strategy', None))
    m_mt = hparams.get('mask_strategy_mt', hparams.get('mask_strategy', None))
    if isinstance(m_wt, str) and m_wt.lower() == 'none': m_wt = None
    if isinstance(m_mt, str) and m_mt.lower() == 'none': m_mt = None
    if m_wt is None and 'mask_strategy_wt' not in hparams and 'mask_strategy' not in hparams and 'block_mask_wt' in hparams:
        m_wt = 'independent' if float(hparams['block_mask_wt']) > 0.5 else None
    if m_mt is None and 'mask_strategy_mt' not in hparams and 'mask_strategy' not in hparams and 'block_mask_mt' in hparams:
        m_mt = ('marginal' if bool(hparams.get('block_marginal_mt', False)) else 'independent') if float(hparams['block_mask_mt']) > 0.5 else None
    # 'random' (each mutated site masked with probability --mask_prob) is a training-time regime: a model trained that way is scored
    # unmasked unless the caller asks for marginal / independent.
    if m_wt == 'random': m_wt = None
    if m_mt == 'random': m_mt = None
    if m_wt == m_mt:
        ckpt_mask_strategy = m_wt
    else:
        ckpt_mask_strategy = {'wt': m_wt, 'mt': m_mt}

    return {
        'wt_config': wt_config,
        'mt_config': mt_config,
        'adapter_mode': 'fused' if (bool(hparams.get('shared_adapter', False)) or bool(hparams.get('freeze_backbone', False))) else hparams.get('adapter_mode', 'dual'),
        'lora_mode': hparams.get('lora_mode', 'ensemble'),
        'calibration': calibration_from_hparams(hparams),
        'mask_strategy': ckpt_mask_strategy,
        'native_cond_for_mt': bool(hparams.get('native_cond_for_mt', False)),
        'mask_native_cond_struct': bool(hparams.get('mask_native_cond_struct', False)),
        'fused_antisymmetric': bool(hparams.get('fused_antisymmetric', False)),
        'plddt_mode': plddt_mode_from_hparams(hparams),
        'default_plddt_one': plddt_mode_from_hparams(hparams) == 'one',
        'sequence_only': bool(hparams.get('sequence_only', False)),
        'disable_calibration': bool(hparams.get('disable_calibration', False)),
        'backbone': resolve_backbone(hparams.get('backbone', DEFAULT_BACKBONE)),
        'mlp_head': bool(hparams.get('mlp_head', False)),
        'mlp_hidden_dim': int(hparams.get('mlp_hidden_dim', 512)),
        'mlp_raw_output': bool(hparams.get('mlp_raw_output', False)),
        'mlp_antisym_diff': bool(hparams.get('mlp_antisym_diff', False)),
        'freeze_backbone': bool(hparams.get('freeze_backbone', False)),
        'residual_mt_lora': bool(hparams.get('residual_mt_lora', False)),
    }


def calibration_from_hparams(hparams: dict) -> dict:
    """The calibration-head settings a checkpoint was trained with, which inference must reproduce.

    A key missing from ``hparams`` means the checkpoint predates the flag, and the project defaults apply:
      tie_mt_scale False      an independent MT scale. This one is also a fact about such a checkpoint: its MT head's own
                              scale is a trained weight (the released small model's is 0.217 against its WT scale of
                              0.340), so tying would score a different model.
      per_mutation_bias True  the bias once per mutated position. This one is a decision, not a fact: legacy
                              checkpoints were trained with one bias per item, so scoring them per mutation
                              shifts a k-mutant's calibrated prediction by (k - 1) * bias and leaves every single
                              unchanged. It is the one convention the project keeps, so predictions computed per
                              item under the legacy convention are not directly comparable.
    """
    return {'tie_mt_scale': bool(hparams.get('tie_mt_scale', False)),
            'per_mutation_bias': bool(hparams.get('per_mutation_bias', True))}


def resolve_calibration(checkpoint_cal: Optional[dict], tie_mt_scale: Optional[bool] = None,
                        per_mutation_bias: Optional[bool] = None) -> dict:
    """Calibration settings for an inference model: an explicit flag wins, then the checkpoint's own settings, then
    the project defaults (untied scale, bias per mutated position)."""
    cal = dict(calibration_from_hparams({}))
    cal.update(checkpoint_cal or {})
    if tie_mt_scale is not None:
        cal['tie_mt_scale'] = bool(tie_mt_scale)
    if per_mutation_bias is not None:
        cal['per_mutation_bias'] = bool(per_mutation_bias)
    return cal


def warn_sigma_zero_settings(
    sigma: float,
    disable_calibration: bool = False,
    plddt_mode: str = 'zero',
    has_checkpoint: bool = True,
    sequence_only: bool = False,
    backbone: str = DEFAULT_BACKBONE,
    lora_alpha_wt: Optional[float] = None,
    lora_alpha_mt: Optional[float] = None,
    mask_strategy: Optional[Union[str, dict]] = None,
) -> list[str]:
    """Emit warnings when running zero-shot (sigma == 0 or alpha_wt == alpha_mt == 0) with non-standard settings."""
    msgs: list[str] = []
    if lora_alpha_wt is not None or lora_alpha_mt is not None:
        wt_zero = (float(lora_alpha_wt) == 0.0) if lora_alpha_wt is not None else (float(sigma) == 0.0)
        mt_zero = (float(lora_alpha_mt) == 0.0) if lora_alpha_mt is not None else (float(sigma) == 0.0)
        is_zero_lora = wt_zero and mt_zero
    else:
        is_zero_lora = (float(sigma) == 0.0)
    if not is_zero_lora:
        return msgs
    if has_checkpoint and not disable_calibration:
        msg = (
            "sigma=0 disables LoRA adapters, but trained calibration heads (calibration_head_wt / "
            "calibration_head_mt) remain active and rescale/shift zero-shot log-odds (including unequal "
            "WT vs MT scale weighting in Dual-view and kcal/mol RMSE). Pass --disable_calibration for "
            "true zero-shot log-odds."
        )
        logging.warning(msg)
        msgs.append(msg)
    if str(plddt_mode).strip().lower() == 'zero' and not sequence_only and not is_esmc_backbone(backbone):
        msg = (
            "sigma=0 with plddt_mode='zero' passes per_res_plddt=None (all zeros), which does not match "
            "standard ESM3 zero-shot inference (per_res_plddt=1.0 on finite coordinates) and can decrease "
            "zero-shot performance. Pass --plddt_mode one (or --plddt_mode infer) for typical zero-shot scoring."
        )
        logging.warning(msg)
        msgs.append(msg)

    def _norm_mask(val) -> Optional[str]:
        if val is None:
            return None
        s = str(val).strip().lower()
        if s in ('', 'none'):
            return None
        if s == 'chain':
            return 'independent'
        return s

    if isinstance(mask_strategy, dict):
        m_wt = _norm_mask(mask_strategy.get('wt'))
        m_mt = _norm_mask(mask_strategy.get('mt'))
        is_independent_mask = (m_wt == 'independent' and m_mt == 'independent')
        mask_desc = f"WT={m_wt or 'none'}, MT={m_mt or 'none'}"
    else:
        m_eff = _norm_mask(mask_strategy)
        is_independent_mask = (m_eff == 'independent')
        mask_desc = m_eff or 'none (unmasked)'

    if not is_independent_mask:
        msg = (
            f"sigma=0 with mask_strategy={mask_desc!r} scores pretrained backbone logits without "
            "independent per-site masking; unmasked positions suffer from self-copying (the model sees "
            "the input amino acid at the mutated site, distorting zero-shot log-odds), and non-independent "
            "masking differs from standard masked zero-shot scoring. Pass --mask_strategy independent "
            "(or --zero_shot) for true zero-shot log-odds."
        )
        logging.warning(msg)
        msgs.append(msg)
    return msgs


def _handle_mutated_backbone(sequence, coords, structure_tokens, backbone_mutation=None, assert_wt=False, assert_mut=False, mask_ctx=False, mask_struct_only=False):
    """Apply (or assert) a background ``backbone_mutation`` and optionally mask its structure/coordinates."""
    corrected_seq = sequence
    if backbone_mutation:
        for single_m in backbone_mutation.split(':'):
            mutated_backbone_pos = int(single_m[1:-1])
            wt, mut = single_m[0], single_m[-1]
            if assert_wt:
                if corrected_seq[mutated_backbone_pos-1] != wt:
                    raise AssertionError(f"Expected {wt} at pos {mutated_backbone_pos}, found {corrected_seq[mutated_backbone_pos-1]}. Note: Chain breaks ('|') may shift sequence indices.")
                corrected_seq = list(corrected_seq)
                corrected_seq[mutated_backbone_pos-1] = mut
                corrected_seq = "".join(corrected_seq)
            elif assert_mut:
                if corrected_seq[mutated_backbone_pos-1] != mut:
                    raise AssertionError(f"Expected {mut} at pos {mutated_backbone_pos}, found {corrected_seq[mutated_backbone_pos-1]}. Note: Chain breaks ('|') may shift sequence indices.")

            if (mask_ctx or mask_struct_only) and mutated_backbone_pos and structure_tokens is not None:
                structure_tokens[:, mutated_backbone_pos] = C.STRUCTURE_MASK_TOKEN
            if mask_ctx and mutated_backbone_pos and coords is not None:
                coords[:, mutated_backbone_pos, :, :] = np.nan
        
    return corrected_seq, coords, structure_tokens


def preprocess_structure(model, pdb_path, chain, dev, backbone_mutation, assert_wt=False, assert_mut=False, mask_ctx=False, mask_struct_only=False):
    """Load a PDB/mmCIF chain or complex, encode ESM3 structure tokens, and tokenize the sequence.

    Pads coordinates with ``inf``, pLDDT with ``0.0``, and structure tokens with BOS/EOS wrappers
    to match ESM3's sequence tokenization layout. Skips structure encoding on sequence-only ESMC models.
    """
    if isinstance(chain, str):
        chains = chain.split(',')
    elif isinstance(chain, (list, tuple)):
        chains = list(chain)
    else:
        chains = [chain]

    if len(chains) == 1:
        protein_chain = ProteinChain.from_pdb(pdb_path, chains[0], is_predicted=not is_experimental_pdb(pdb_path))
        coords, plddt, residue_index = protein_chain.to_structure_encoder_inputs()
        seq = protein_chain.sequence
    else:
        protein_chain = ProteinComplex.from_pdb(pdb_path).as_chain(force_conversion=True)
        coords, plddt, residue_index = protein_chain.to_structure_encoder_inputs()
        seq = protein_chain.sequence

    if getattr(model, 'structure_encoder', None) is not None:
        coords_enc = coords.to(dev, dtype=torch.float32)
        _, structure_tokens = model.structure_encoder.encode(coords_enc, residue_index=residue_index.to(dev))
        structure_tokens = F.pad(structure_tokens, (1, 1), value=C.STRUCTURE_PAD_TOKEN)
        if structure_tokens.shape[1] > 0:
            structure_tokens[:, 0], structure_tokens[:, -1] = C.STRUCTURE_BOS_TOKEN, C.STRUCTURE_EOS_TOKEN
    else:
        structure_tokens = None

    coords = F.pad(coords.to(dev, dtype=model.dtype), (0, 0, 0, 0, 1, 1), value=torch.inf)

    corrected_seq, masked_coords, masked_struct = _handle_mutated_backbone(
        seq, coords, structure_tokens, backbone_mutation, assert_wt, assert_mut, mask_ctx, mask_struct_only=mask_struct_only)

    seq_tokens_list = model.sequence_tokenizer.encode(corrected_seq)
    seq_tokens = torch.tensor(seq_tokens_list, dtype=torch.long).unsqueeze(0).to(dev)
        
    return (
        seq_tokens,
        masked_coords.to(dev),
        F.pad(plddt.to(dev, dtype=torch.float32), (1, 1), value=0.0).to(dev),
        masked_struct.to(dev) if masked_struct is not None else None,
        corrected_seq,
    )


def _prepare_sparse_batch(model, muts_list, dev):
    """
    Constructs a lightweight, memory-efficient sparse batch tensor representation 
    for mutational indexes, mapping AAs directly to model vocab IDs.
    """
    if not muts_list: raise AssertionError("muts_list is empty.")
    B, max_muts = len(muts_list), max(1, max(len(m) for m in muts_list))

    # Vectorized build: one numpy allocation per tensor, a single pass over
    # the mutations, and exactly one tensor construction per output (instead
    # of O(B) per-row torch.tensor() calls + 3 pad_sequence passes).
    mut_pos_arr = np.zeros((B, max_muts), dtype=np.int64)
    wt_id_arr = np.full((B, max_muts), C.SEQUENCE_PAD_TOKEN, dtype=np.int64)
    mt_id_arr = np.full((B, max_muts), C.SEQUENCE_PAD_TOKEN, dtype=np.int64)

    for i, muts in enumerate(muts_list):
        for j, (w, p, m) in enumerate(muts):
            m_tid, w_tid = model.vocab.get(m), model.vocab.get(w)
            if m_tid is None or w_tid is None:
                raise AssertionError(f"Failed to map amino acids '{w}' or '{m}' to the tokenizer vocabulary.")
            mut_pos_arr[i, j] = p
            wt_id_arr[i, j] = w_tid
            mt_id_arr[i, j] = m_tid

    lengths = np.fromiter(map(len, muts_list), dtype=np.int64, count=B)
    mut_mask_arr = np.arange(max_muts, dtype=np.int64)[None, :] < lengths[:, None]

    return {
        'mut_pos': torch.from_numpy(mut_pos_arr).to(dev),
        'wt_id': torch.from_numpy(wt_id_arr).to(dev),
        'mt_id': torch.from_numpy(mt_id_arr).to(dev),
        'mut_mask': torch.from_numpy(mut_mask_arr).to(dev)
    }


@contextlib.contextmanager
def _dtype_autocast(model, dev):
    """
    Context manager that enables CUDA autocast in the model's native dtype.

    Required for the dense MT scoring path: a bf16 ESM3 has a bf16
    ``plddt_projection`` linear, so an fp32 ``plddt`` input must be
    autocast to bf16 or the matmul raises a dtype mismatch.

    It is a no-op (``contextlib.nullcontext()``) when:
      * the device is not CUDA (no CUDA autocast to enable), or
      * the model is fp32 — ``torch.autocast`` rejects ``torch.float32``
        as a target dtype, so fp32 inference must not enter autocast.
    """
    if dev.type == 'cuda' and model.dtype != torch.float32:
        with torch.autocast(device_type='cuda', dtype=model.dtype):
            yield
    else:
        yield


@torch.no_grad()
def infer_mutants(model, df: pd.DataFrame, batch_size: int = 16, device=None, backbone_mutation=None, optimize_wt_pass=True, quiet=False, skip_additive=True, skip_reverse=False, mask_strategy=None, calculate_distances=False, ignore_mismatch=True, auto_batch=None, gate_singles_epistasis: bool = False) -> pd.DataFrame:
    """Evaluate mutational stability and epistasis for variants of a single protein structure.

    Validates ``mut_type_renumbered`` against the loaded structure, deduplicates unique variant
    queries (including constituent single mutants unless ``skip_additive=True``), scores them via
    :meth:`MSRModel.score_screening_batch`, and returns a DataFrame with ``wt_lora_pred``,
    ``mt_lora_pred``, ``combined_pred`` (``(1 - lambda) * WT + lambda * MT``), and ensemble
    epistasis ``epi_pred = combined_pred - wt_lora_pred`` (``0.0`` on singles).
    """
    if df.empty:
        logging.warning("infer_mutants received an empty DataFrame. Returning an empty result.")
        return pd.DataFrame()

    unique_structs = df[['pdb_file', 'code', 'chain']].drop_duplicates()
    if len(unique_structs) > 1:
        raise AssertionError(f"infer_mutants received multiple structures ({len(unique_structs)}). Execution is restricted to a single structure per run.")

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    all_results = []
    
    pdb = unique_structs['pdb_file'].iloc[0]
    code = unique_structs['code'].iloc[0]
    raw_chain = unique_structs['chain'].iloc[0]
    chain = str(raw_chain).strip() if not isinstance(raw_chain, (list, tuple)) else raw_chain
    
    seq_toks, coords, plddt, struct_toks, wt_seq_str = preprocess_structure(
        model, pdb, chain, dev, backbone_mutation, assert_wt=True,
        mask_struct_only=bool(backbone_mutation and getattr(model, 'mask_native_cond_struct', False)))
    
    dist_matrix = None
    if calculate_distances:
        from esm_msr.preprocess import compute_pairwise_heavy_atom_dist_matrix
        dist_matrix = compute_pairwise_heavy_atom_dist_matrix(coords)
        
    cached_wt_esm3 = None
    wt_mask_strat = mask_strategy.get('wt') if isinstance(mask_strategy, dict) else mask_strategy
    if optimize_wt_pass and wt_mask_strat is None:
        with _dtype_autocast(model, dev):
            out = model._get_esm3_outputs(seq_toks, coords, struct_toks, plddt)

        cached_wt_esm3 = {
            'seq': seq_toks,
            'logits': model._logits_from_esm3_output(out, 'wt'),
            'embeddings': getattr(out, 'embeddings', None)
        }

    _hb = (auto_batch.log if (auto_batch is not None and getattr(auto_batch, 'log', None)) else (lambda m: logging.info(m)))
    _t = time.time()
    valid_rows = []
    # Column lists up front: df.iterrows() rebuilds a Series per row (~100x
    # slower than tolist() + zip for pure string work).
    renum_col = df['mut_type_renumbered'].astype(str).tolist()
    pdb_col = df['mut_type_pdb'].astype(str).tolist()
    wt_len = len(wt_seq_str)
    for k, (renum_str, pdb_str) in enumerate(zip(renum_col, pdb_col)):
        if k and k % 100_000 == 0:
            _hb(f"    [PREP] validating mutations {k}/{len(df)} ({time.time()-_t:.0f}s)")
        muts, is_valid = [], True
        seen_pos = set()
        for m_str in renum_str.split(':'):
            if len(m_str) < 3: 
                is_valid = False
                break
            
            wt, mt = m_str[0], m_str[-1]
            try:
                pos = int(m_str[1:-1])
            except ValueError:
                raise AssertionError(f"Could not parse integer position from mutation string: {m_str}. Are you feeding PDB indices into mut_type_renumbered?")
            
            if pos < 1 or pos > wt_len or mt not in model.vocab:
                raise IndexError(f"Invalid mutation {m_str} mapping against sequence len {wt_len}")
            elif wt_seq_str[pos-1] != wt:
                logging.warning(f'Mismatch in inference.infer_mutants: at position {pos}, expected {wt}, got {wt_seq_str[pos-1]}')
                if not ignore_mismatch:
                    is_valid = False; break
            if pos in seen_pos:
                raise AssertionError(
                    f"Duplicate mutation position {pos} in multi-mutant '{renum_str}'. "
                    "Each residue position may appear at most once per multi-mutant."
                )
            seen_pos.add(pos)
            muts.append((wt, pos, mt))
        
        if is_valid and muts: 
            valid_rows.append({
                'mut_type_renumbered': renum_str, 
                'mut_type_pdb': pdb_str,
                'muts': muts, 
                'pdb_file': pdb, 
                'code': code, 
                'chain': chain
            })
    
    _hb(f"    [PREP] validated {len(valid_rows)}/{len(df)} rows in {time.time()-_t:.0f}s")

    if not valid_rows: 
        raise AssertionError("No valid rows were produced after checking mutations against the structure.")

    muts_to_score = set()
    for r in valid_rows:
        muts_tup = tuple(r['muts'])
        muts_to_score.add(muts_tup)
        if not skip_additive and len(muts_tup) > 1:
            for single_m in muts_tup:
                muts_to_score.add((single_m,))
    
    muts_to_score_list = list(muts_to_score)
    _t = time.time()
    sparse_batch = _prepare_sparse_batch(model, muts_to_score_list, dev)
    _hb(f"    [PREP] sparse batch built for {len(muts_to_score_list)} unique mutations in {time.time()-_t:.0f}s")
    
    if not quiet:
        logging.info(f"Scoring {len(muts_to_score_list)} unique mutations via {'DEDUPLICATION' if mask_strategy else 'DENSE'} strategy...")
        
    with _dtype_autocast(model, dev):
        out = model.score_screening_batch(
            wt_sequence_tokens=seq_toks,
            mut_pos=sparse_batch['mut_pos'],
            wt_id=sparse_batch['wt_id'],
            mt_id=sparse_batch['mt_id'],
            mut_mask=sparse_batch['mut_mask'],
            coords=coords,
            structure_tokens=struct_toks,
            plddt=plddt,
            mask_strategy=mask_strategy,
            batch_size=batch_size,
            skip_reverse=skip_reverse,
            cached_wt_esm3=cached_wt_esm3,
            quiet=quiet,
            auto_batch=auto_batch,
            is_native_cond=bool(backbone_mutation),
        )
    
    # Pull all GPU results to host with three bulk copies instead of three
    # .item() device syncs per mutant.
    _wt_vals = out['wt_lora_pred'].cpu().tolist()
    _mt_vals = out['mt_lora_pred'].cpu().tolist()
    _comb_vals = out['combined_pred'].cpu().tolist()
    preds = {
        mut_tup: {
            'wt_lora': _wt_vals[i],
            'mt_lora': _mt_vals[i],
            'combined': _comb_vals[i]
        }
        for i, mut_tup in enumerate(muts_to_score_list)
    }
        
    for r in tqdm(valid_rows, desc='Constructing output dataframe', disable=quiet):
        muts = r['muts']
        muts_tup = tuple(muts)
        
        res_dict = {
            'pdb_file': r['pdb_file'], 'code': r['code'], 'chain': r['chain'], 
            'mut_type_renumbered': r['mut_type_renumbered'],
            'mut_type_pdb': r['mut_type_pdb']
        }
        
        if skip_additive or len(muts) == 1:
            wt_tot = preds[muts_tup]['wt_lora']
            mt_tot = preds[muts_tup]['mt_lora']
            comb_tot = wt_tot if (gate_singles_epistasis and len(muts) == 1) else preds[muts_tup]['combined']
            # Ensemble epistasis: comb(AB) - WT(AB) = epistasis_weight * (MT(AB) - WT(AB)) = 0.5 * (MT - WT) at default weight 0.5;
            # identically 0.0 on single mutants. Raw MT - WT (= 2 * dddG) is retained separately as mt_lora_dddg_pred.
            epi_tot = (comb_tot - wt_tot) if len(muts) > 1 else 0.0
            mt_dddg = (mt_tot - wt_tot) if len(muts) > 1 else 0.0
            res_dict.update({
                'wt_lora_pred': wt_tot, 'mt_lora_pred': mt_tot, 
                'combined_pred': comb_tot, 'combined_dddg_pred': epi_tot,
                'epi_pred': epi_tot, 'mt_lora_dddg_pred': mt_dddg,
            })
        else:
            wt_add = sum(preds[(m,)]['wt_lora'] for m in muts)
            mt_add = sum(preds[(m,)]['mt_lora'] for m in muts)
            comb_add = wt_add if gate_singles_epistasis else sum(preds[(m,)]['combined'] for m in muts)
            
            wt_tot = preds[muts_tup]['wt_lora']
            mt_tot = preds[muts_tup]['mt_lora']
            comb_tot = preds[muts_tup]['combined']
            # Authoritative 1x ensemble epistasis: comb(AB) - WT(AB) = epistasis_weight * (MT(AB) - WT(AB)).
            epi_tot = comb_tot - wt_tot
            mt_dddg = mt_tot - wt_tot
            
            res_dict.update({
                'wt_lora_pred_additive': wt_add, 'wt_lora_dddg_pred': wt_tot - wt_add, 'wt_lora_pred': wt_tot, 
                'mt_lora_pred_additive': mt_add, 'mt_lora_dddg_pred': mt_dddg, 'mt_lora_pred': mt_tot, 
                'combined_pred_additive': comb_add, 'combined_dddg_pred': comb_tot - comb_add, 'combined_pred': comb_tot,
                'epi_pred': epi_tot,
            })

        if calculate_distances and len(muts) == 2:
            res_dict['dist'] = dist_matrix[muts[0][1], muts[1][1]].item()
            
        all_results.append(res_dict)

    out = pd.DataFrame(all_results) if all_results else pd.DataFrame()
    out = out.dropna(how='all', axis=1)

    return out

def configure_base_model_location(loc_str: Optional[str], backbone: Optional[str] = None) -> Optional[str]:
    """Configure local base-model weight overrides (ESMC-6B snapshot dir or ESM3/ESMC data/weights/*.pth root).

    Returns the previous working directory when ``os.chdir`` was used (so callers can restore it in a ``finally``
    block), or ``None`` when no directory change was required.
    """
    if not loc_str:
        return None
    bb = resolve_backbone(backbone) if backbone is not None else None
    base_loc = Path(os.path.abspath(os.path.expanduser(loc_str)))

    # 1. Check ESMC-6B snapshot layout (remapped safetensors or sharded HF snapshot)
    esmc6b_dir = base_loc.parent if base_loc.is_file() else base_loc
    if bb in (None, 'esmc_6b'):
        if is_complete_esmc_6b_dir(esmc6b_dir):
            os.environ['ESMC6B_DIR'] = str(esmc6b_dir)
            return None
        if esmc6b_dir.is_dir() and (esmc6b_dir / "snapshots").is_dir():
            for snap in sorted((esmc6b_dir / "snapshots").iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if is_complete_esmc_6b_dir(snap):
                    os.environ['ESMC6B_DIR'] = str(snap)
                    return None
        if bb == 'esmc_6b':
            raise AssertionError(
                f"Could not locate ESMC-6B weights using base_model_loc: '{loc_str}'. "
                "Ensure the path points to a complete ESMC-6B snapshot directory "
                "(containing model.safetensors.index.json + shards, or esmc_6b_bf16_remapped.safetensors)."
            )

    # 2. Check ESM3 / ESMC-600M / ESMC-300M data/weights/*.pth layout
    if bb is not None and bb in BACKBONE_WEIGHT_RELPATH and BACKBONE_WEIGHT_RELPATH[bb].endswith('.pth'):
        valid_rels = [Path(BACKBONE_WEIGHT_RELPATH[bb])]
    else:
        valid_rels = [Path(p) for p in BACKBONE_WEIGHT_RELPATH.values() if p.endswith('.pth')]
    valid_names = {p.name for p in valid_rels}
    valid_root = None
    matched_rel = None

    if base_loc.is_file() and base_loc.name in valid_names and len(base_loc.parents) >= 3:
        potential_root = base_loc.parents[2]
        rel = Path('data/weights') / base_loc.name
        if (potential_root / rel).is_file():
            valid_root, matched_rel = potential_root, rel
    elif base_loc.is_dir():
        for level in range(3):
            if level > 0 and level - 1 >= len(base_loc.parents):
                break
            potential_root = base_loc.parents[level - 1] if level > 0 else base_loc
            for rel in valid_rels:
                if (potential_root / rel).is_file():
                    valid_root, matched_rel = potential_root, rel
                    break
            if valid_root is not None:
                break

    if not valid_root or matched_rel is None:
        raise AssertionError(
            f"Could not locate ESM weights using base_model_loc: '{loc_str}'. "
            "Ensure the path points to an ESM3/ESMC weights root (containing data/weights/*.pth) "
            "or a complete ESMC-6B snapshot directory (containing model.safetensors.index.json or esmc_6b_bf16_remapped.safetensors)."
        )

    os.environ['INFRA_PROVIDER'] = "1"
    prev_cwd = os.getcwd()
    os.chdir(valid_root)
    assert os.path.exists(os.path.join(os.getcwd(), str(matched_rel))), "Model file verification failed after changing directory."
    return prev_cwd


if __name__ == "__main__":
    import sys as _sys
    for _stream in (_sys.stdout, _sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass
    try:
        from esm_msr.models import MSRModel
    except ImportError:
        from models import MSRModel

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Run ESM3 mutant stability inference with MSRModel. Enforces single-structure processing.")

    # Data IO and Execution Args
    parser.add_argument("--input_csv", type=str, default=None, help="Path to input CSV. MUST contain only ONE unique pdb_file and chain combination. Must include a mutation column (mut_type, mut_type_renumbered, or mut_type_pdb)")
    parser.add_argument("--output_csv", type=str, required=True, help="Path to save output CSV")
    
    # Structure arguments (Used if input_csv is not provided)
    parser.add_argument("--pdb_file", type=str, default=None, help="Path to PDB file (used if --input_csv is not provided)")
    parser.add_argument("--code", type=str, default="protein", help="Protein code")
    parser.add_argument("--chain", type=str, default="A", help="Chain ID")

    # Structural Preprocessing Arguments
    parser.add_argument("--model_missing_regions", action="store_true", help="Use PDBFixer to repair missing loops/atoms in the PDB.")
    parser.add_argument("--skip_fix_noncanonical", action="store_true", help="Skip replacing non-canonical residues with canonical equivalents.")
    parser.add_argument("--renumber_pdb", action="store_true", help="Sequentially renumber the PDB from 1. WARNING: Will break CSV mappings reliant on prior PDB index.")

    # Screening Arguments
    parser.add_argument("--mode", type=str, choices=['singles', 'doubles', 'singles+doubles'], default='singles', help="Mutation screening mode")
    parser.add_argument("--screen_residues", type=str, default=None, help="Comma-separated list of PDB indices to screen (mutually exclusive with screen_residues_except)")
    parser.add_argument("--screen_residues_except", type=str, default=None, help="Comma-separated list of PDB indices to exclude from screen (mutually exclusive with screen_residues)")
    parser.add_argument("--mutations", type=str, default=None, help="Comma-separated list of sequence-index mutations (e.g., A12C,A12C:D15E) to score directly.")
    parser.add_argument("--distance_threshold", type=float, default=-1.0, help="Maximum heavy atom distance (Angstroms) for pairing double mutants. <= 0 means all pairs.")
    parser.add_argument("--calculate_distances", action="store_true", help="Calculate pairwise heavy atom distance for doubles")

    # Runtime configuration
    parser.add_argument("--batch_size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run inference on")
    parser.add_argument("--backbone_mutation", type=str, default=None, help="Backbone mutation applied across structures")
    parser.add_argument("--no_optimize_wt_pass", action="store_true", help="Disable the caching of the Wild Type pass")
    parser.add_argument('--mask_strategy', type=str, choices=['none', 'marginal', 'independent'], default=None,
                        help="Symmetric masking strategy applied to both WT and MT passes ('none' forces unmasked).")
    parser.add_argument('--mask_strategy_wt', type=str, choices=['none', 'marginal', 'independent'], default=None)
    parser.add_argument('--mask_strategy_mt', type=str, choices=['none', 'marginal', 'independent'], default=None)
    parser.add_argument("--skip_additive", action="store_true", help="Skip single mutation sub-calculations for multis")
    parser.add_argument("--skip_reverse", action="store_true", help="Skip the MT pass if predicting purely from WT adapters")

    # Checkpoint configuration
    parser.add_argument("--zero_shot", action="store_true",
                        help="Canonical zero-shot preset (ESM3-small-open or selected --backbone ESMC): omits LoRA checkpoints "
                             "(alpha=0), sets --mask_strategy independent, --plddt_mode one (on ESM3), and --disable_calibration.")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to .safetensors/.pt/.ckpt file, or HuggingFace URI 'hf://owner/repo[/subfolder][/file.safetensors]'.")
    parser.add_argument("--load_wt_lora_only", action="store_true", help="Discard mutant adapter weights when loading checkpoints")
    parser.add_argument("--lora_config", type=str, default=None, help="Path to JSON file containing LoRA config")
    parser.add_argument("--hparams_path", type=str, default=None, help="Path to lightning hparams.yaml file")
    parser.add_argument("--sigma", type=float, default=1.0, help="Tied multiplier for both WT and MT LoRA alpha parameters.")
    parser.add_argument("--lora_alpha_wt", type=float, default=None,
                        help="Direct override for WT LoRA alpha (replaces hparams lora_alpha_wt * sigma).")
    parser.add_argument("--lora_alpha_mt", type=float, default=None,
                        help="Direct override for MT LoRA alpha (replaces hparams lora_alpha_mt * sigma).")
    parser.add_argument("--epistasis_weight", type=float, default=0.5,
                        help="Blend weight lambda in (1 - lambda) * y_WT + lambda * y_MT (default 0.5). Lower values (e.g. 0.1-0.33) "
                             "favor additive main effects on functional/DMS assays; 0.5-0.6 favors thermodynamic stability.")
    parser.add_argument("--gate_singles_epistasis", action=argparse.BooleanOptionalAction, default=False,
                        help="When enabled, set combined_pred = wt_lora_pred on k=1 single mutants (where epistasis is identically zero).")
    parser.add_argument("--tie_mt_scale", action=argparse.BooleanOptionalAction, default=None,
                        help="Share the WT calibration scale with the MT head. Default: what the checkpoint was trained "
                             "with (its hparams; OFF when the key is missing, as for the released models).")
    parser.add_argument("--per_mutation_bias", action=argparse.BooleanOptionalAction, default=None,
                        help="Apply the calibration bias once per mutated position. Default: what the checkpoint was "
                             "trained with (its hparams; ON when the key is missing, which for legacy "
                             "checkpoints trained with one bias per item shifts multi-mutants by (k - 1) * bias).")
    parser.add_argument("--disable_calibration", action="store_true",
                        help="Bypass affine calibration heads (return raw LLR sums). Recommended with --sigma 0 for true zero-shot ESM3 scoring.")
    parser.add_argument("--cal_scale_wt", type=float, default=None,
                        help="Optional manual WT calibration scale (> 0), overriding checkpoint weights.")
    parser.add_argument("--cal_bias_wt", type=float, default=None,
                        help="Optional manual WT calibration bias, overriding checkpoint weights.")
    parser.add_argument("--cal_scale_mt", type=float, default=None,
                        help="Optional manual MT calibration scale (> 0; detaches --tie_mt_scale), overriding checkpoint weights.")
    parser.add_argument("--cal_bias_mt", type=float, default=None,
                        help="Optional manual MT calibration bias, overriding checkpoint weights.")
    
    # Model configuration
    parser.add_argument("--backbone", type=str, default=None, choices=list(BACKBONE_CHOICES),
                        help="Pretrained ESM backbone ('esm3_sm_open_v0', 'esmc_600m', 'esmc_300m', 'esmc_6b'). Default: checkpoint hparams ('esm3_sm_open_v0' when missing).")
    parser.add_argument("--log_likelihood", action="store_true", help="Process raw logits into log likelihoods")
    parser.add_argument("--plddt_mode", type=str, default=None, choices=["zero", "one", "infer"],
                        help="pLDDT conditioning passed to ESM3: 'zero' (zeros), 'one' (1.0 on finite coords), "
                             "or 'infer' (real pLDDTs normalized to [0, 1], falling back to 1.0 on crystal/unscored PDBs). "
                             "Default: checkpoint hparams ('zero' when missing).")
    parser.add_argument("--use_plddt", action="store_true", help="Deprecated alias for --plddt_mode infer")
    parser.add_argument("--default_plddt_one", action=argparse.BooleanOptionalAction, default=None,
                        help="Deprecated alias for --plddt_mode one (when True) / --plddt_mode zero (when False).")
    parser.add_argument("--sequence_only", action=argparse.BooleanOptionalAction, default=None,
                        help="Opt-in sequence-only ablation: omit structure_coords, structure_tokens, and per_res_plddt. "
                             "Default: checkpoint hparams (False when missing).")
    parser.add_argument("--quaternary_mode", type=str, default="single_chain", help="How to handle quaternary structure")
    parser.add_argument("--model_dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])

    # Model source
    parser.add_argument('--base_model_loc', type=str, default=None,
                        help="Optional local base model directory/file (ESM3/ESMC .pth root or ESMC-6B snapshot folder).")

    args = parser.parse_args()

    if args.zero_shot and args.checkpoint_path is not None:
        raise AssertionError(
            "--zero_shot cannot be combined with --checkpoint_path. "
            "Omit --zero_shot and pass --sigma 0.0 to run a checkpoint zero-LoRA control."
        )

    if args.checkpoint_path and str(args.checkpoint_path).strip().lower().startswith("hf://"):
        args.checkpoint_path = resolve_checkpoint_spec(args.checkpoint_path)

    if args.screen_residues and args.screen_residues_except:
        raise AssertionError("Error: --screen_residues and --screen_residues_except cannot be used at the same time.")
        
    has_screen_args = args.screen_residues is not None or args.screen_residues_except is not None

    if args.input_csv and args.mutations:
        raise AssertionError("Error: --input_csv and --mutations cannot be used at the same time.")
        
    if has_screen_args and args.mutations:
        raise AssertionError("Error: --mutations cannot be used with --screen_residues or --screen_residues_except.")
        
    if has_screen_args and args.input_csv:
        raise AssertionError("Error: --input_csv cannot be used with --screen_residues or --screen_residues_except.")


    # Extract target structure details
    target_pdb = args.pdb_file
    target_chain = args.chain

    if args.input_csv:
        if not os.path.isfile(args.input_csv):
            raise AssertionError(f"Input CSV file does not exist: {args.input_csv}")
        try:
            input_df = pd.read_csv(args.input_csv, dtype={'chain': str})
        except Exception as e:
            raise AssertionError(f"Failed to read input CSV: {e}")
            
        required_cols = {'pdb_file', 'code', 'chain'}
        if not required_cols.issubset(input_df.columns):
            raise AssertionError(f"Input CSV missing required base columns. Expected: {required_cols}. Found: {set(input_df.columns)}")
        input_df['chain'] = input_df['chain'].astype(str).str.strip()
            
        unique_structs = input_df[['pdb_file', 'chain']].drop_duplicates()
        if len(unique_structs) > 1:
            raise AssertionError("This script processes one structure per execution. Found multiple in CSV.")
            
        target_pdb = unique_structs['pdb_file'].iloc[0]
        target_chain = str(unique_structs['chain'].iloc[0]).strip()

    # Handle Downloading if PDB missing
    if not target_pdb:
        if args.code and args.chain:
            logging.info(f"PDB file not specified. Attempting to download {args.code}...")
            dl_res = download_pdb(args.code, output_dir='./data/structures', file_format='pdb', get_fasta=True)
            if not dl_res.get('pdb'):
                raise AssertionError(f"Failed to download PDB {args.code}. Provide a valid --pdb_file.")
            target_pdb = dl_res['pdb']
        else:
            raise AssertionError("Either --input_csv, or --pdb_file, or both --code and --chain must be provided.")

    # Track original structure/chain identifiers so multi-character mmCIF chains (e.g. 'AA')
    # can be remapped to 1-char PDB chains internally and restored cleanly in the output CSV.
    original_pdb_path = target_pdb
    original_target_chain = target_chain

    # Convert mmCIF (.cif / .mmcif) inputs to a single-model PDB before preprocessing or ESM3 loading.
    do_prep = (not args.skip_fix_noncanonical) or args.model_missing_regions or args.renumber_pdb
    was_mmcif = is_mmcif_path(target_pdb)
    if was_mmcif:
        src_p = Path(target_pdb)
        cif_pdb = str(
            src_p.with_name(f"{src_p.stem}_inference_prep.pdb")
            if do_prep
            else src_p.with_name(f"{src_p.stem}_from_cif.pdb")
        )
        logging.info(f"Converting mmCIF input '{target_pdb}' (chain '{target_chain}') to PDB...")
        target_pdb, mapped_chain = convert_mmcif_to_pdb(target_pdb, cif_pdb, target_chain=target_chain)
        if mapped_chain is not None:
            if str(mapped_chain) != str(target_chain):
                logging.info(
                    f"Remapped multi-character mmCIF chain '{target_chain}' -> PDB chain '{mapped_chain}' "
                    "(original chain ID will be restored in the output CSV)."
                )
            target_chain = mapped_chain
            args.chain = mapped_chain
        args.pdb_file = target_pdb
        if args.input_csv:
            input_df['pdb_file'] = target_pdb
            input_df['chain'] = target_chain

    # Apply Preprocessing Interventions
    if do_prep:
        src_p = Path(target_pdb)
        if was_mmcif:
            prep_pdb = target_pdb
        else:
            prep_pdb = str(src_p.with_name(f"{src_p.stem}_inference_prep.pdb"))
            shutil.copy(target_pdb, prep_pdb)
        
        if not args.skip_fix_noncanonical:
            logging.info("Replacing non-canonical residues...")
            fix_noncanonical_residues(prep_pdb, prep_pdb, verbose=False)
            
        if args.model_missing_regions:
            logging.info("Repairing missing regions with PDBFixer...")
            success = repair_pdb(prep_pdb, prep_pdb, chain_id=target_chain)
            if not success:
                raise AssertionError(f"repair_pdb failed for {prep_pdb} chain {target_chain}.")
                
        if args.renumber_pdb:
            logging.info("Renumbering PDB residues sequentially...")
            renumber_pdb(prep_pdb, prep_pdb)
            
        target_pdb = prep_pdb
        args.pdb_file = target_pdb

        if args.input_csv:
            input_df['pdb_file'] = target_pdb

    # Finalize DataFrame
    if args.input_csv:
        input_df = standardize_input_df(input_df, args.backbone_mutation)
    else:
        input_df = generate_screening_df(args)
    
    # Config loading
    has_manual_cal = any(
        v is not None for v in (args.cal_scale_wt, args.cal_bias_wt, args.cal_scale_mt, args.cal_bias_mt)
    )
    if args.zero_shot:
        if args.checkpoint_path is not None:
            raise AssertionError(
                "--zero_shot cannot be combined with --checkpoint_path. "
                "Omit --zero_shot and pass --sigma 0.0 to run a checkpoint zero-LoRA control."
            )
        if has_manual_cal:
            raise AssertionError("--zero_shot disables calibration heads and cannot be combined with --cal_* overrides.")
        if (args.lora_alpha_wt is not None and float(args.lora_alpha_wt) != 0.0) or (
            args.lora_alpha_mt is not None and float(args.lora_alpha_mt) != 0.0
        ):
            raise AssertionError("--zero_shot requires zero LoRA alpha (omit --lora_alpha_wt/--lora_alpha_mt or set to 0).")

    eff_sigma = 0.0 if args.zero_shot else float(args.sigma)
    lora_config = None
    adapter_mode = "dual"
    lora_mode = "ensemble"
    checkpoint_cal = None
    ckpt_mask_strategy = None
    native_cond_for_mt = False
    mask_native_cond_struct = False
    fused_antisymmetric = False
    ckpt_plddt_mode = 'one' if args.zero_shot else 'zero'
    ckpt_sequence_only = False
    ckpt_disable_calibration = bool(args.zero_shot)
    ckpt_backbone = DEFAULT_BACKBONE
    ckpt_residual_mt_lora = False

    if args.lora_config:
        try:
            if os.path.isfile(args.lora_config):
                with open(args.lora_config, 'r') as f:
                    lora_config = json.load(f)
            else:
                lora_config = json.loads(args.lora_config)
                
            adapter_mode = lora_config.get('adapter_mode', 'dual')
            lora_mode = lora_config.get('lora_mode', 'ensemble')
            checkpoint_cal = calibration_from_hparams(lora_config)
            ckpt_mask_strategy = lora_config.get('mask_strategy')
            native_cond_for_mt = bool(lora_config.get('native_cond_for_mt', False))
            mask_native_cond_struct = bool(lora_config.get('mask_native_cond_struct', False))
            fused_antisymmetric = bool(lora_config.get('fused_antisymmetric', False))
            ckpt_plddt_mode = 'one' if args.zero_shot else plddt_mode_from_hparams(lora_config)
            ckpt_sequence_only = bool(lora_config.get('sequence_only', False))
            ckpt_disable_calibration = bool(args.zero_shot) or bool(lora_config.get('disable_calibration', False))
            ckpt_backbone = resolve_backbone(lora_config.get('backbone', DEFAULT_BACKBONE))
            ckpt_residual_mt_lora = bool(lora_config.get('residual_mt_lora', False))

            apply_lora_alpha_overrides(
                lora_config['wt_config'],
                lora_config['mt_config'],
                sigma=eff_sigma,
                lora_alpha_wt=0.0 if args.zero_shot else args.lora_alpha_wt,
                lora_alpha_mt=0.0 if args.zero_shot else args.lora_alpha_mt,
            )

        except Exception as e:
            raise AssertionError(f"Failed to parse explicitly provided --lora_config: {e}")
    else:
        if not args.hparams_path and args.checkpoint_path:
            sibling_hparams = os.path.join(os.path.dirname(args.checkpoint_path), 'hparams.yaml')
            if os.path.exists(sibling_hparams):
                args.hparams_path = sibling_hparams

        if args.hparams_path:
            logging.info(f"Extracting LoRA config from hparams file: {args.hparams_path}")
            parsed_config = parse_hparams_to_lora_config(
                args.hparams_path,
                sigma=eff_sigma,
                lora_alpha_wt=0.0 if args.zero_shot else args.lora_alpha_wt,
                lora_alpha_mt=0.0 if args.zero_shot else args.lora_alpha_mt,
            )
            adapter_mode = parsed_config.get('adapter_mode', 'dual')
            lora_mode = parsed_config.get('lora_mode', 'ensemble')
            checkpoint_cal = parsed_config.get('calibration')
            ckpt_mask_strategy = parsed_config.get('mask_strategy')
            native_cond_for_mt = bool(parsed_config.get('native_cond_for_mt', False))
            mask_native_cond_struct = bool(parsed_config.get('mask_native_cond_struct', False))
            fused_antisymmetric = bool(parsed_config.get('fused_antisymmetric', False))
            ckpt_plddt_mode = 'one' if args.zero_shot else plddt_mode_from_hparams(parsed_config)
            ckpt_sequence_only = bool(parsed_config.get('sequence_only', False))
            ckpt_disable_calibration = bool(args.zero_shot) or bool(parsed_config.get('disable_calibration', False))
            ckpt_backbone = resolve_backbone(parsed_config.get('backbone', DEFAULT_BACKBONE))
            ckpt_residual_mt_lora = bool(parsed_config.get('residual_mt_lora', False))
            lora_config = {
                'wt_config': parsed_config['wt_config'],
                'mt_config': parsed_config['mt_config']
            }
        elif not args.checkpoint_path and (
            args.zero_shot
            or eff_sigma == 0.0
            or (
                args.lora_alpha_wt is not None and float(args.lora_alpha_wt) == 0.0
                and args.lora_alpha_mt is not None and float(args.lora_alpha_mt) == 0.0
            )
        ):
            logging.info("Using built-in minimal zero-shot LoRA config (no checkpoint or hparams file provided).")
            lora_config = build_zeroshot_lora_config()
        else:
            raise AssertionError(
                "Either --lora_config, --hparams_path, --checkpoint_path (with sibling hparams.yaml), "
                "or --zero_shot must be provided."
            )

    if args.plddt_mode is not None:
        eff_plddt_mode = resolve_plddt_mode(plddt_mode=args.plddt_mode)
    elif args.use_plddt:
        eff_plddt_mode = 'infer'
    elif args.default_plddt_one is not None:
        eff_plddt_mode = 'one' if args.default_plddt_one else 'zero'
    else:
        eff_plddt_mode = ckpt_plddt_mode
    eff_backbone = resolve_backbone(args.backbone if args.backbone is not None else ckpt_backbone)
    if args.checkpoint_path is not None and args.backbone is not None and eff_backbone != ckpt_backbone:
        raise AssertionError(
            f"Requested --backbone '{eff_backbone}' does not match checkpoint hparams backbone '{ckpt_backbone}'. "
            f"Omit --backbone to auto-detect from the checkpoint, pass --zero_shot to score pretrained '{eff_backbone}', "
            f"or select a checkpoint trained on '{eff_backbone}'."
        )
    eff_sequence_only = (ckpt_sequence_only if args.sequence_only is None else bool(args.sequence_only)) or is_esmc_backbone(eff_backbone)
    eff_disable_calibration = bool(args.disable_calibration) or ckpt_disable_calibration
    if eff_disable_calibration and has_manual_cal:
        raise AssertionError(
            "Manual calibration overrides (--cal_scale_wt/--cal_bias_wt/--cal_scale_mt/--cal_bias_mt) "
            "cannot be combined with --disable_calibration."
        )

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
        raise AssertionError(
            f"Requested --device '{args.device}', but CUDA is not available in this Python environment. "
            "Switch Compute Device to 'cpu' (or 'mps' on Apple Silicon), or install a CUDA-enabled PyTorch build."
        )
    if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise AssertionError(
            "Requested --device 'mps', but Apple Metal (MPS) is not available in this Python environment. "
            "Switch Compute Device to 'cpu'."
        )
    if device.type == "cpu" and (
        model_dtype == torch.float16
        or (model_dtype == torch.bfloat16 and not is_esmc_backbone(eff_backbone))
    ):
        raise AssertionError(
            f"--model_dtype '{args.model_dtype}' is not supported for {eff_backbone} on CPU. "
            "Use --model_dtype float32 when running on CPU."
        )

    cal = resolve_calibration(checkpoint_cal, args.tie_mt_scale, args.per_mutation_bias)
    eff_alpha_wt = lora_config['wt_config'].get('lora_alpha') if isinstance(lora_config.get('wt_config'), dict) else None
    eff_alpha_mt = lora_config['mt_config'].get('lora_alpha') if isinstance(lora_config.get('mt_config'), dict) else None
    warn_sigma_zero_settings(
        sigma=eff_sigma,
        disable_calibration=eff_disable_calibration,
        plddt_mode=eff_plddt_mode,
        has_checkpoint=(args.checkpoint_path is not None),
        sequence_only=eff_sequence_only,
        backbone=eff_backbone,
        lora_alpha_wt=eff_alpha_wt,
        lora_alpha_mt=eff_alpha_mt,
        mask_strategy=eff_mask_strategy,
    )
    logging.info(f"Initializing MSRModel ({eff_backbone}) on {device} (dtype: {model_dtype}, adapter: {adapter_mode}, lora: {lora_mode}, "
                 f"alpha_wt: {eff_alpha_wt}, alpha_mt: {eff_alpha_mt}, "
                 f"plddt_mode: {eff_plddt_mode}, disable_calibration: {eff_disable_calibration}, "
                 f"tie_mt_scale: {cal['tie_mt_scale']}, per_mutation_bias: {cal['per_mutation_bias']}, mask_strategy: {eff_mask_strategy})...")

    saved_path = configure_base_model_location(args.base_model_loc, backbone=eff_backbone)
    try:
        model = MSRModel(
            lora_config=lora_config,
            shared_scale_init=1,
            shared_bias_init=0,
            inference_mode=True,
            log_likelihood=args.log_likelihood,
            plddt_mode=eff_plddt_mode,
            sequence_only=eff_sequence_only,
            quaternary_mode=args.quaternary_mode,
            model_dtype=model_dtype,
            adapter_mode=adapter_mode,
            lora_mode=lora_mode,
            tie_mt_scale=cal['tie_mt_scale'],
            per_mutation_bias=cal['per_mutation_bias'],
            native_cond_mt_input=native_cond_for_mt,
            mask_native_cond_struct=mask_native_cond_struct,
            fused_antisymmetric=fused_antisymmetric,
            epistasis_weight=args.epistasis_weight,
            disable_calibration=eff_disable_calibration,
            backbone=eff_backbone,
            residual_mt_lora=ckpt_residual_mt_lora,
        )
    finally:
        if saved_path is not None:
            os.chdir(saved_path)

    if args.checkpoint_path is not None:
        model.load_lora_weights(checkpoint_path=args.checkpoint_path, load_wt_only=args.load_wt_lora_only)

    model.apply_calibration_overrides(
        scale_wt=args.cal_scale_wt,
        bias_wt=args.cal_bias_wt,
        scale_mt=args.cal_scale_mt,
        bias_mt=args.cal_bias_mt,
    )

    model.to(device)
    model.eval()

    logging.info(f"Starting inference for {len(input_df)} mutations...")
    
    results_df = infer_mutants(
        model=model,
        df=input_df,
        batch_size=args.batch_size,
        device=device,
        backbone_mutation=args.backbone_mutation,
        optimize_wt_pass=not args.no_optimize_wt_pass,
        quiet=False,
        skip_additive=args.skip_additive,
        skip_reverse=args.skip_reverse,
        mask_strategy=eff_mask_strategy,
        calculate_distances=args.calculate_distances,
        gate_singles_epistasis=args.gate_singles_epistasis,
    )

    if results_df.empty:
        logging.warning("No valid results were produced. Check your inputs or mut_type formatting.")
    else:
        if original_target_chain is not None and str(original_target_chain) != str(target_chain):
            results_df['chain'] = str(original_target_chain)
            results_df['pdb_file'] = str(original_pdb_path)
        out_parent = os.path.dirname(os.path.abspath(args.output_csv))
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        results_df.to_csv(args.output_csv, index=False)
        logging.info(f"Successfully saved {len(results_df)} inference predictions to {args.output_csv}.")