"""ESM-MSR model architectures, LoRA adapter routing, calibration heads, and scoring engines.

Defines :class:`ESM3PredictorBase` and :class:`MSRModel` wrapping ESM3 or ESMC backbones
with dual (wild-type + mutant-context) or fused PEFT LoRA adapters, affine calibration heads
(:class:`CalibrationHead`), optional pre-Tobit range bounding (:class:`SigmoidRangeHead`),
and optional MLP probe heads (:class:`MLPProbeHead`).
"""
import json
import logging
import os
import shutil
from pathlib import Path
import time
import copy
from collections import defaultdict
from typing import Dict, Any, Optional, Union, TYPE_CHECKING
from tqdm import tqdm
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from esm.pretrained import ESM3_sm_open_v0
from esm.utils.constants import esm3 as C
from peft import LoraConfig, get_peft_model

from esm_msr.config import (
    BACKBONE_CHOICES,
    BACKBONE_NUM_BLOCKS,
    BACKBONE_WEIGHT_RELPATH,
    DEFAULT_BACKBONE,
    is_esmc_backbone,
    resolve_backbone,
)
from esm_msr.plddt import resolve_plddt_mode, resolve_plddt_tensors


def _resolve_esmc_6b_snapshot_dir() -> Path:
    """Locate a complete local snapshot of ``biohub/esmc-6b-2024-12`` (or download via HF Hub)."""
    def _is_complete(d: Path) -> bool:
        if (d / "esmc_6b_bf16_remapped.safetensors").is_file():
            return True
        idx_p = d / "model.safetensors.index.json"
        if not idx_p.is_file():
            return False
        try:
            shards = set(json.loads(idx_p.read_text())["weight_map"].values())
        except Exception:
            return False
        return bool(shards) and all((d / s).is_file() for s in shards)

    env_dir = os.environ.get("ESMC6B_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        if _is_complete(p):
            return p
        raise FileNotFoundError(f"ESMC6B_DIR={env_dir!r} does not contain a complete biohub/esmc-6b-2024-12 snapshot.")

    for direct_cand in (
        Path.home() / ".cache" / "huggingface" / "esmc-6b-2024-12",
    ):
        if direct_cand.is_dir() and _is_complete(direct_cand):
            return direct_cand

    hub_roots = []
    for env_k in ("HF_HUB_CACHE",):
        v = os.environ.get(env_k, "").strip()
        if v:
            hub_roots.append(Path(v))
    for env_k in ("HF_HOME",):
        v = os.environ.get(env_k, "").strip()
        if v:
            hub_roots.append(Path(v) / "hub")
    hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for root in hub_roots:
        snaps = root / "models--biohub--esmc-6b-2024-12" / "snapshots"
        if snaps.is_dir():
            for cand in sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if cand.is_dir() and _is_complete(cand):
                    return cand

    from huggingface_hub import snapshot_download
    return Path(snapshot_download("biohub/esmc-6b-2024-12"))


def _load_esmc_6b_model(*, use_flash_attn: bool = True, bf16_transformer_linears: bool = True) -> nn.Module:
    """Stream-load ``biohub/esmc-6b-2024-12`` (6.35B, 80 layers, d=2560, 40 heads) directly into ``esm.models.esmc.ESMC``.

    Uses sequential file reads (avoiding slow mmap page faults on mounted filesystems) and prefers a pre-remapped compact
    ``esmc_6b_bf16_remapped.safetensors`` file (~11.8 GiB) when present so CPU RAM stays ~12.5 GiB and GPU
    allocation stays ~11.9 GiB.
    """
    import gc
    from safetensors.torch import load as st_load
    from esm.layers.rotary import RotaryEmbedding
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    snap_dir = _resolve_esmc_6b_snapshot_dir()

    with torch.device("meta"):
        model = ESMC(
            d_model=2560,
            n_heads=40,
            n_layers=80,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=use_flash_attn,
        )

    t0 = time.perf_counter()
    fast_bf16 = snap_dir / "esmc_6b_bf16_remapped.safetensors"
    if bf16_transformer_linears and fast_bf16.is_file():
        if str(fast_bf16.resolve()).startswith("/mnt/"):
            raw = fast_bf16.read_bytes()
            sd = st_load(raw)
            del raw
            gc.collect()
        else:
            from safetensors.torch import load_file as st_load_file
            sd = st_load_file(str(fast_bf16), device="cpu")
    else:
        idx_data = json.loads((snap_dir / "model.safetensors.index.json").read_text())
        weight_map: Dict[str, str] = idx_data["weight_map"]
        by_shard: Dict[str, list[str]] = defaultdict(list)
        for k, shard in weight_map.items():
            by_shard[shard].append(k)

        def _remap(raw_key: str) -> str:
            if raw_key.startswith("esmc."):
                return raw_key[len("esmc."):]
            if raw_key.startswith("lm_head."):
                return "sequence_head." + raw_key[len("lm_head."):]
            return raw_key

        sd = {}
        for shard_name in sorted(by_shard.keys()):
            raw = (snap_dir / shard_name).read_bytes()
            shard_d = st_load(raw)
            del raw
            for raw_key in by_shard[shard_name]:
                k = _remap(raw_key)
                t = shard_d.pop(raw_key)
                if (
                    bf16_transformer_linears
                    and k.startswith("transformer.blocks.")
                    and k.endswith(".weight")
                    and t.ndim == 2
                ):
                    sd[k] = t.to(torch.bfloat16)
                else:
                    sd[k] = t.to(torch.float32)
            del shard_d
            gc.collect()

    model.load_state_dict(sd, strict=True, assign=True)
    del sd
    gc.collect()

    # Materialize non-persistent RotaryEmbedding.inv_freq buffers on CPU in fp32 (meta init left them on meta).
    for mod in model.modules():
        if isinstance(mod, RotaryEmbedding):
            mod.device = None
            mod.reset_parameters()

    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [n for n, b in model.named_buffers() if b.is_meta]
    if meta_left:
        raise RuntimeError(f"ESMC-6B meta tensors left unmaterialized: {meta_left[:5]}")

    logging.info(
        f"[esmc_6b] Loaded biohub/esmc-6b-2024-12 from {snap_dir} in {time.perf_counter() - t0:.1f}s "
        f"(bf16_transformer_linears={bf16_transformer_linears}, fast_bf16={fast_bf16.is_file()}, use_flash_attn={use_flash_attn})"
    )
    return model


def load_backbone_model(
    backbone: str = DEFAULT_BACKBONE,
    *,
    use_flash_attn: Optional[bool] = None,
    bf16_transformer_linears: bool = True,
) -> nn.Module:
    """Load the requested pretrained ESM3 or ESMC backbone on CPU."""
    name = resolve_backbone(backbone)
    if name == 'esm3_sm_open_v0':
        return ESM3_sm_open_v0()
    flash = bool(torch.cuda.is_available()) if use_flash_attn is None else bool(use_flash_attn)
    if name == 'esmc_6b':
        return _load_esmc_6b_model(use_flash_attn=flash, bf16_transformer_linears=bf16_transformer_linears)
    from esm.pretrained import ESMC_300M_202412, ESMC_600M_202412
    if name == 'esmc_600m':
        return ESMC_600M_202412(device='cpu', use_flash_attn=flash)
    if name == 'esmc_300m':
        return ESMC_300M_202412(device='cpu', use_flash_attn=flash)
    raise ValueError(f"Unsupported backbone {backbone!r}.")

if TYPE_CHECKING:  # the annotation on score_screening_batch is a string, but it should still resolve
    from esm_msr.auto_batch import AutoBatchSizer


_COMPILED_ESMC_CACHE: Dict[tuple, Any] = {}
_ESMC_COMPILE_FAILED: bool = False


def _has_c_compiler() -> bool:
    """Return True if a usable C compiler for TorchInductor/Triton is available on PATH."""
    if os.name == "nt":
        return False
    cc_env = os.environ.get("CC", "").strip()
    if cc_env:
        return bool(shutil.which(cc_env) or os.path.isfile(cc_env))
    return any(shutil.which(cand) for cand in ("gcc", "cc", "clang"))


def _is_esmc_compile_error(exc: BaseException) -> bool:
    """Return True if ``exc`` is a TorchDynamo/TorchInductor/Triton compilation failure."""
    cls = type(exc)
    name = cls.__name__
    if name in (
        "BackendCompilerFailed",
        "InductorError",
        "CalledProcessError",
        "TritonMissing",
        "CompilerError",
        "FileNotFoundError",
        "PermissionError",
        "OSError",
    ):
        return True
    mod = getattr(cls, "__module__", "") or ""
    if mod.startswith(("torch._inductor", "torch._dynamo", "triton")):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if any(tok in msg for tok in ("c compiler", "triton", "inductor", "dynamo", "ptxas", "gcc")):
            return True
    return False


def _get_compiled_esmc_block(kind: str, rank: int):
    global _ESMC_COMPILE_FAILED
    impl = _esmc_expanded_block_impl if kind == "expanded" else _esmc_base_block_impl
    if _ESMC_COMPILE_FAILED or os.environ.get("ESM_MSR_ESMC_COMPILE", "1") == "0":
        return impl
    if not _has_c_compiler():
        _ESMC_COMPILE_FAILED = True
        logging.info(
            "[esmc] No C compiler (gcc/cc/clang) found on PATH; using eager fused ESMC blocks "
            "instead of torch.compile."
        )
        return impl
    key = (kind, int(rank))
    fn = _COMPILED_ESMC_CACHE.get(key)
    if fn is None:
        try:
            import torch._dynamo as _dynamo
            if int(_dynamo.config.cache_size_limit) < 32:
                _dynamo.config.cache_size_limit = 32
        except Exception:
            pass
        fn = torch.compile(impl, dynamic=True)
        _COMPILED_ESMC_CACHE[key] = fn
    return fn


def _esmc_expanded_block_impl(
    x: torch.Tensor,
    ln1_w: torch.Tensor,
    ln1_b: Optional[torch.Tensor],
    qkv_w: torch.Tensor,
    qkv_A: torch.Tensor,
    qkv_B: torch.Tensor,
    qkv_scale: float,
    qln_w: torch.Tensor,
    qln_b: Optional[torch.Tensor],
    kln_w: torch.Tensor,
    kln_b: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_w: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: Optional[torch.Tensor],
    ffn1_w: torch.Tensor,
    ffn1_A: torch.Tensor,
    ffn1_B: torch.Tensor,
    ffn1_scale: float,
    ffn3_w: torch.Tensor,
    ffn3_A: torch.Tensor,
    ffn3_B: torch.Tensor,
    ffn3_scale: float,
    n_heads: int,
    inv_sf: float,
    drop_p: float,
    training: bool,
) -> torch.Tensor:
    """Exact fused ESMC UnifiedTransformerBlock with expanded LoRA (QKV + FFN1 + FFN3), fp32 residual & bf16 GEMMs."""
    h = F.layer_norm(x, (x.shape[-1],), ln1_w, ln1_b).to(torch.bfloat16)
    qkv = F.linear(h, qkv_w)
    h_d = F.dropout(h, p=drop_p, training=training) if (training and drop_p > 0.0) else h
    qkv = qkv + F.linear(F.linear(h_d, qkv_A.to(torch.bfloat16)), qkv_B.to(torch.bfloat16)) * qkv_scale
    q, k, v = qkv.chunk(3, dim=-1)
    q = F.layer_norm(q, (q.shape[-1],), qln_w, qln_b).to(torch.bfloat16)
    k = F.layer_norm(k, (k.shape[-1],), kln_w, kln_b).to(torch.bfloat16)
    B, S, D = q.shape
    Hd = D // n_heads
    q = q.view(B, S, n_heads, Hd)
    k = k.view(B, S, n_heads, Hd)
    v = v.view(B, S, n_heads, Hd)
    d2 = cos.shape[-1]
    c = cos.view(1, S, 1, d2)
    s = sin.view(1, S, 1, d2)
    q1, q2 = q[..., :d2], q[..., d2:2 * d2]
    k1, k2 = k[..., :d2], k[..., d2:2 * d2]
    q = torch.cat([q1 * c - q2 * s, q1 * s + q2 * c], dim=-1)
    k = torch.cat([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1)
    ctx = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    ctx = ctx.transpose(1, 2).reshape(B, S, D)
    x = x + F.linear(ctx, out_w) * inv_sf
    h2 = F.layer_norm(x, (x.shape[-1],), ln2_w, ln2_b).to(torch.bfloat16)
    h2_d = F.dropout(h2, p=drop_p, training=training) if (training and drop_p > 0.0) else h2
    up = F.linear(h2, ffn1_w) + F.linear(F.linear(h2_d, ffn1_A.to(torch.bfloat16)), ffn1_B.to(torch.bfloat16)) * ffn1_scale
    u1, u2 = up.chunk(2, dim=-1)
    act = F.silu(u1) * u2
    act_d = F.dropout(act, p=drop_p, training=training) if (training and drop_p > 0.0) else act
    down = F.linear(act, ffn3_w) + F.linear(F.linear(act_d, ffn3_A.to(torch.bfloat16)), ffn3_B.to(torch.bfloat16)) * ffn3_scale
    return x + down * inv_sf


def _esmc_base_block_impl(
    x: torch.Tensor,
    ln1_w: torch.Tensor,
    ln1_b: Optional[torch.Tensor],
    qkv_w: torch.Tensor,
    qln_w: torch.Tensor,
    qln_b: Optional[torch.Tensor],
    kln_w: torch.Tensor,
    kln_b: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_w: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: Optional[torch.Tensor],
    ffn1_w: torch.Tensor,
    ffn3_w: torch.Tensor,
    n_heads: int,
    inv_sf: float,
) -> torch.Tensor:
    """Exact fused ESMC UnifiedTransformerBlock without LoRA (for frozen layers / disabled adapters)."""
    h = F.layer_norm(x, (x.shape[-1],), ln1_w, ln1_b).to(torch.bfloat16)
    qkv = F.linear(h, qkv_w)
    q, k, v = qkv.chunk(3, dim=-1)
    q = F.layer_norm(q, (q.shape[-1],), qln_w, qln_b).to(torch.bfloat16)
    k = F.layer_norm(k, (k.shape[-1],), kln_w, kln_b).to(torch.bfloat16)
    B, S, D = q.shape
    Hd = D // n_heads
    q = q.view(B, S, n_heads, Hd)
    k = k.view(B, S, n_heads, Hd)
    v = v.view(B, S, n_heads, Hd)
    d2 = cos.shape[-1]
    c = cos.view(1, S, 1, d2)
    s = sin.view(1, S, 1, d2)
    q1, q2 = q[..., :d2], q[..., d2:2 * d2]
    k1, k2 = k[..., :d2], k[..., d2:2 * d2]
    q = torch.cat([q1 * c - q2 * s, q1 * s + q2 * c], dim=-1)
    k = torch.cat([k1 * c - k2 * s, k1 * s + k2 * c], dim=-1)
    ctx = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    ctx = ctx.transpose(1, 2).reshape(B, S, D)
    x = x + F.linear(ctx, out_w) * inv_sf
    h2 = F.layer_norm(x, (x.shape[-1],), ln2_w, ln2_b).to(torch.bfloat16)
    up = F.linear(h2, ffn1_w)
    u1, u2 = up.chunk(2, dim=-1)
    act = F.silu(u1) * u2
    down = F.linear(act, ffn3_w)
    return x + down * inv_sf


def _extract_esmc_fast_block(blk: nn.Module):
    """Return ``(kind, tuple_of_tensors_and_scalars)`` if ``blk`` matches our exact compiled ESMC block, else None."""
    if not getattr(blk, "use_plain_attn", False) or getattr(blk, "use_geom_attn", False):
        return None
    attn = getattr(blk, "attn", None)
    ffn = getattr(blk, "ffn", None)
    if attn is None or ffn is None or getattr(attn.rotary, "interleaved", True) or getattr(attn.rotary, "scale", None) is not None:
        return None
    if not isinstance(attn.q_ln, nn.LayerNorm) or not isinstance(attn.k_ln, nn.LayerNorm):
        return None
    ln1, qkv_m = attn.layernorm_qkv[0], attn.layernorm_qkv[1]
    out_m = attn.out_proj
    ln2, ffn1_m, ffn3_m = ffn[0], ffn[1], ffn[3]
    if not isinstance(out_m, nn.Linear) or out_m.bias is not None or out_m.weight.dtype != torch.bfloat16:
        return None
    if getattr(ln1, "eps", 1e-5) != 1e-5 or getattr(ln2, "eps", 1e-5) != 1e-5 or getattr(attn.q_ln, "eps", 1e-5) != 1e-5 or getattr(attn.k_ln, "eps", 1e-5) != 1e-5:
        return None

    def _unpack_lora(mod):
        if isinstance(mod, nn.Linear):
            if mod.bias is not None or mod.weight.dtype != torch.bfloat16:
                return None
            return ("base", mod.weight)
        base = getattr(mod, "base_layer", None)
        if not isinstance(base, nn.Linear) or base.bias is not None or base.weight.dtype != torch.bfloat16:
            return None
        if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
            return ("base", base.weight)
        active = getattr(mod, "active_adapters", None)
        if not active or len(active) != 1:
            return None
        a = active[0]
        if a not in getattr(mod, "lora_A", {}):
            return ("base", base.weight)
        if getattr(mod, "use_dora", {}).get(a, False):
            return None
        dp = mod.lora_dropout[a]
        drop_p = float(dp.p) if hasattr(dp, "p") else 0.0
        return ("lora", base.weight, mod.lora_A[a].weight, mod.lora_B[a].weight, float(mod.scaling[a]), drop_p)

    u_qkv = _unpack_lora(qkv_m)
    u_f1 = _unpack_lora(ffn1_m)
    u_f3 = _unpack_lora(ffn3_m)
    if u_qkv is None or u_f1 is None or u_f3 is None:
        return None
    inv_sf = 1.0 / float(blk.scaling_factor)
    nh = int(attn.n_heads)
    if u_qkv[0] == "base" and u_f1[0] == "base" and u_f3[0] == "base":
        return ("base", (
            ln1.weight, ln1.bias, u_qkv[1],
            attn.q_ln.weight, attn.q_ln.bias, attn.k_ln.weight, attn.k_ln.bias,
            out_m.weight, ln2.weight, ln2.bias, u_f1[1], u_f3[1], nh, inv_sf,
        ))
    if u_qkv[0] == "lora" and u_f1[0] == "lora" and u_f3[0] == "lora" and u_qkv[5] == u_f1[5] == u_f3[5]:
        return ("expanded", (
            ln1.weight, ln1.bias, u_qkv[1], u_qkv[2], u_qkv[3], u_qkv[4],
            attn.q_ln.weight, attn.q_ln.bias, attn.k_ln.weight, attn.k_ln.bias,
            out_m.weight, ln2.weight, ln2.bias,
            u_f1[1], u_f1[2], u_f1[3], u_f1[4],
            u_f3[1], u_f3[2], u_f3[3], u_f3[4],
            nh, inv_sf, u_qkv[5], bool(blk.training),
        ))
    return None


def _resolve_esmc_ckpt_layers(n_layers: int, B: int, L: int, device: torch.device, grad_checkpointing: bool, ckpt_group: int = 4) -> int:
    """Return number of leading transformer blocks to checkpoint (0..n_layers) while keeping VRAM safely below card cap."""
    if not grad_checkpointing or not torch.is_grad_enabled() or n_layers <= 0:
        return 0
    if device.type != "cuda":
        return n_layers
    env_budget = os.environ.get("ESM_MSR_ESMC_UNCKPT_BUDGET_GB", "").strip()
    if env_budget:
        budget_gb = float(env_budget)
    else:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if total_gb >= 70.0:
            budget_gb = 45.0
        elif total_gb >= 28.0:
            budget_gb = 9.0
        elif total_gb >= 18.0:
            budget_gb = 2.5
        else:
            budget_gb = 0.0
    if budget_gb <= 0.0:
        return n_layers
    tokens = max(1, int(B) * int(L))
    # Empirical ESMC-6B un-checkpointed activation cost: ~0.088 MiB/tok/layer; use conservative 0.105 MiB/tok/layer.
    gib_per_layer = (0.105 / 1024.0) * tokens
    n_unckpt = max(0, min(n_layers, int(budget_gb // max(gib_per_layer, 1e-6))))
    n_ckpt = n_layers - n_unckpt
    step = max(1, int(ckpt_group))
    if 0 < n_ckpt < n_layers:
        n_ckpt = min(n_layers, ((n_ckpt + step - 1) // step) * step)
    return n_ckpt


class ESM3PredictorBase(nn.Module):
    """Base class for stability prediction models using ESM3 or ESMC."""
    def __init__(self, esm_model: nn.Module, backbone: str = DEFAULT_BACKBONE):
        super().__init__()
        self.model = esm_model
        self.backbone = resolve_backbone(backbone)
        self._is_esmc = is_esmc_backbone(self.backbone)

        if hasattr(esm_model, 'tokenizers') and hasattr(esm_model.tokenizers, 'sequence'):
             self.sequence_tokenizer = self.model.tokenizers.sequence
        elif hasattr(esm_model, 'tokenizer') and esm_model.tokenizer is not None:
             self.sequence_tokenizer = self.model.tokenizer
        else:
             raise AttributeError("Could not find sequence tokenizer in the provided ESM model.")

        if self._is_esmc:
             self.structure_encoder = None
        else:
             try:
                  self.structure_encoder = self.model.get_structure_encoder()
             except AttributeError:
                  raise AttributeError("Could not find structure encoder for the provided ESM model.")

        self.vocab = self.sequence_tokenizer.get_vocab()
        self.valid_canonical_aas = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        self.canonical_aa_token_ids = [self.vocab.get(wt_aa) for wt_aa in self.valid_canonical_aas]
        
        if None in self.canonical_aa_token_ids:
            raise AssertionError("Failed to map some canonical amino acids to tokenizer vocabulary.")
            
        self.register_buffer('canonical_idx_tensor', torch.tensor(self.canonical_aa_token_ids, dtype=torch.long))
        self.plddt_mode = 'zero'
        self.default_plddt_one = False
        self.sequence_only = bool(self._is_esmc)

    def _effective_plddt_mode(self) -> str:
        explicit = getattr(self, 'plddt_mode', None)
        if explicit is not None and explicit != 'zero':
            return resolve_plddt_mode(plddt_mode=explicit)
        # Preserve legacy tests / callers that mutate .use_plddt or .default_plddt_one directly
        return resolve_plddt_mode(
            default_plddt_one=bool(getattr(self, 'default_plddt_one', False)),
            use_plddt=bool(getattr(self, 'use_plddt', False)),
            default='zero',
        )

    @staticmethod
    def _forward_esmc_fast(
        esmc_mod: nn.Module,
        sequence_tokens: torch.Tensor,
        *,
        grad_checkpointing: bool = False,
        ckpt_group: int = 4,
        read_positions: Optional[torch.Tensor] = None,
    ):
        """Exact ESMC forward skipping unused per-layer ``hidden_states`` stacking and supporting block checkpointing.

        Vanilla ``ESMC.forward`` unpads/pads and calls ``torch.stack(hiddens)`` across every layer (80 layers on
        ESMC-6B -> >1.2 GB wasted per forward and breaks activation checkpointing). ESM-MSR only consumes
        ``sequence_logits``.

        Additional exact-equivalence accelerations:
        - Passes ``seq_id=None`` whenever no padding token is present so PyTorch selects native FlashAttention-2 SDPA.
        - Uses a ``torch.compile(dynamic=True)`` fused ESMC block (no ``einops``/PEFT fp32 input copy overhead) on CUDA
          under bf16 autocast when blocks match the standard ``expanded`` / base layout (disable via ``ESM_MSR_ESMC_COMPILE=0``).
        - Supports adaptive partial activation checkpointing (checkpoints only the leading prefix needed for VRAM headroom).
        - When ``read_positions`` (``[B, K]``) is supplied, gathers hidden states at those positions BEFORE the position-wise
          final LayerNorm and ``sequence_head`` MLP, avoiding ``L``-fold wasted output-head compute and memory.
        """
        from esm.models.esmc import ESMCOutput, pad_input, unpad_input

        pad_id = esmc_mod.tokenizer.pad_token_id
        has_pad = bool((sequence_tokens == pad_id).any().item())
        sequence_id = (sequence_tokens != pad_id) if has_pad else None
        x = esmc_mod.embed(sequence_tokens)
        B, L = x.shape[:2]

        use_flash = bool(getattr(esmc_mod, "_use_flash_attn", False))
        if use_flash:
            flash_seq_id = sequence_id if sequence_id is not None else torch.ones((B, L), dtype=torch.bool, device=x.device)
            x, indices, *_ = unpad_input(x, flash_seq_id)
        else:
            flash_seq_id = sequence_id
            indices = None

        tr = esmc_mod.transformer
        blocks = tr.blocks
        n_layers = len(blocks)
        n_ckpt = _resolve_esmc_ckpt_layers(n_layers, B, L, x.device, grad_checkpointing, ckpt_group=ckpt_group)

        use_fast_specs = (
            not use_flash
            and sequence_id is None
            and x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and n_layers > 0
        )
        specs = [_extract_esmc_fast_block(blk) for blk in blocks] if use_fast_specs else None
        if specs is not None and any(s is None for s in specs):
            specs = None

        if specs is not None:
            # Ensure block 0 has the same x.requires_grad as blocks 1..N-1 under grad mode to avoid an extra Dynamo recompile.
            if torch.is_grad_enabled() and not x.requires_grad:
                x = x.detach().requires_grad_(True)
            rot0 = blocks[0].attn.rotary
            rot0._update_cos_sin_cache(L, device=x.device, dtype=torch.bfloat16)
            cos, sin = rot0._cos_cached[:L], rot0._sin_cached[:L]

            def _apply_spec(h, spec):
                global _ESMC_COMPILE_FAILED
                kind, t = spec
                if kind == "expanded":
                    impl = _esmc_expanded_block_impl
                    rank = int(t[3].shape[0])
                    call_args = (
                        h, t[0], t[1], t[2], t[3], t[4], t[5],
                        t[6], t[7], t[8], t[9], cos, sin, t[10],
                        t[11], t[12], t[13], t[14], t[15], t[16],
                        t[17], t[18], t[19], t[20], t[21], t[22], t[23], t[24],
                    )
                else:
                    impl = _esmc_base_block_impl
                    rank = 0
                    call_args = (
                        h, t[0], t[1], t[2],
                        t[3], t[4], t[5], t[6], cos, sin, t[7],
                        t[8], t[9], t[10], t[11], t[12], t[13],
                    )
                fn = _get_compiled_esmc_block(kind, rank)
                if fn is impl:
                    return impl(*call_args)
                try:
                    return fn(*call_args)
                except Exception as exc:
                    if not _is_esmc_compile_error(exc):
                        raise
                    if not _ESMC_COMPILE_FAILED:
                        _ESMC_COMPILE_FAILED = True
                        logging.warning(
                            f"[esmc] torch.compile failed ({type(exc).__name__}: {exc}); falling back to eager fused "
                            f"ESMC blocks. Ensure gcc >= 9 is on PATH (and set CC/CXX if needed) to enable "
                            f"compiled blocks, or set ESM_MSR_ESMC_COMPILE=0 to skip compilation."
                        )
                    return impl(*call_args)

            step = max(1, int(ckpt_group))
            for i in range(0, n_ckpt, step):
                sl = specs[i : min(i + step, n_ckpt)]

                def _run_cgrp(h, _sl=sl):
                    for sp in _sl:
                        h = _apply_spec(h, sp)
                    return h

                x = _torch_checkpoint(_run_cgrp, x, use_reentrant=False)
            for sp in specs[n_ckpt:]:
                x = _apply_spec(x, sp)
        else:
            *batch_dims, _ = x.shape
            chain_id = torch.ones(size=batch_dims, dtype=torch.int64, device=x.device) if use_flash else None
            step = max(1, int(ckpt_group))
            for i in range(0, n_ckpt, step):
                group = blocks[i : min(i + step, n_ckpt)]

                def _run_group(h, _seq_id, _cid, _grp=group):
                    for blk in _grp:
                        h = blk(h, _seq_id, None, None, _cid)
                    return h

                x = _torch_checkpoint(_run_group, x, flash_seq_id, chain_id, use_reentrant=False)
            for blk in blocks[n_ckpt:]:
                x = blk(x, flash_seq_id, None, None, chain_id)

        if use_flash:
            x = pad_input(x, indices, B, L)

        if read_positions is not None:
            b_idx = torch.arange(B, device=x.device).unsqueeze(1)
            x = x[b_idx, read_positions]

        x = tr.norm(x)
        sequence_logits = esmc_mod.sequence_head(x)
        return ESMCOutput(sequence_logits=sequence_logits, embeddings=x, hidden_states=None)

    def _get_esm3_outputs(self, sequence_tokens: torch.Tensor, structure_coords: Optional[torch.Tensor] = None, structure_tokens: Optional[torch.Tensor] = None, per_res_plddt: Optional[torch.Tensor] = None, active_model: Optional[nn.Module] = None):
        """Internal helper to run the underlying ESM model's forward pass."""
        def _prepare_input(tensor, expected_dims):
            if tensor is None or not torch.is_tensor(tensor): return None
            if tensor.dim() == expected_dims - 1:
                 tensor = tensor.unsqueeze(0)
            while tensor.dim() > expected_dims and tensor.shape[1] == 1:
                 tensor = tensor.squeeze(1)
            if tensor.dim() != expected_dims:
                 logging.warning(f"Input tensor shape {tensor.shape} doesn't match expected dims {expected_dims} after preparation.")
            return tensor

        target_model = active_model if active_model is not None else self.model
        if isinstance(target_model, _ComposedAdapterView):
            _set_active_adapters(target_model.peft_model, target_model.adapters)
            target_model = target_model.peft_model
        elif getattr(self, 'residual_mt_lora', False) and hasattr(self, 'peft_composed'):
            _set_active_adapters(self.peft_composed, [self.wt_adapter_name])
        runner = target_model.model if hasattr(target_model, 'model') else target_model
        seq = _prepare_input(sequence_tokens, 2)
        if getattr(self, '_is_esmc', False) or is_esmc_backbone(getattr(self, 'backbone', None)):
            return self._forward_esmc_fast(
                target_model.model,
                seq,
                grad_checkpointing=bool(getattr(self, '_grad_checkpointing', False)),
            )
        if getattr(self, 'sequence_only', False):
            # Sequence-only ablation: omit structure tokens, coords, and pLDDT; let ESM3 apply its built-in defaults.
            return runner(
                sequence_tokens=seq,
                structure_coords=None,
                structure_tokens=None,
                per_res_plddt=None,
            )
        coords = _prepare_input(structure_coords, 4)
        struct_tok = _prepare_input(structure_tokens, 2)
        raw_plddt = _prepare_input(per_res_plddt, 2)
        plddt, avg_plddt = resolve_plddt_tensors(self._effective_plddt_mode(), coords, raw_plddt)
        fwd_kwargs = dict(
            sequence_tokens=seq,
            structure_coords=coords,
            structure_tokens=struct_tok,
            per_res_plddt=plddt,
        )
        if avg_plddt is not None:
            fwd_kwargs['average_plddt'] = avg_plddt
        return runner(**fwd_kwargs)


class _ComposedAdapterView:
    """Lightweight non-Module handle directing _get_esm3_outputs to activate a specific set of PEFT adapters.

    Stored as ``self.peft_mt`` under ``residual_mt_lora=True`` so every pass site (training, validation,
    screening, activation checkpointing) automatically activates ``['wt_adapter', 'mt_adapter']`` on the
    single shared ``PeftModel`` without duplicating base weights or mutating ``requires_grad``.
    """
    def __init__(self, peft_model, adapters):
        self.peft_model = peft_model
        self.adapters = tuple(adapters)

    @property
    def training(self) -> bool:
        return getattr(self.peft_model, 'training', False)


def _set_active_adapters(peft_model, adapters) -> None:
    """Set active PEFT adapters on every BaseTunerLayer without calling PeftModel.set_adapter (which mutates requires_grad)."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    active = [adapters] if isinstance(adapters, str) else list(adapters)
    for mod in peft_model.modules():
        if isinstance(mod, BaseTunerLayer):
            mod._active_adapter = list(active)


class _ScaleSource:
    """Plain (non-Module) holder for a shared calibration scale.

    ``mt.scale = wt.scale`` cannot be expressed by assigning the WT head to an attribute of the MT head: nn.Module
    would register it as a submodule, duplicating it in the state dict and in ``parameters()``. This holder is a plain
    object, so the reference stays a Python pointer and ``CalibrationHead.scale`` reads the WT head's live scale.
    """
    def __init__(self, head):
        self.head = head

    @property
    def scale(self):
        return self.head.scale


MASK_STRATEGIES = ('marginal', 'independent')


def pass_mask_strategy(hp, pass_type: str) -> Optional[str]:
    """
    The sequence-masking strategy of one pass, ``--mask_strategy_<pass_type>`` ('none' or unset = unmasked). ``hp`` is anything with
    ``.get``. The motivating pairing is ``marginal`` on the WT pass and ``independent`` on the MT pass: the WT pass then masks both sites
    of a double (it knows WHICH pair is mutated but not to what: pair and line effects, by construction no interaction) and the MT pass
    reads each site masked with the partner's mutant residue visible, the conditional masked marginal of ddG(A|B). The same strategy on
    both passes cannot do this: ``marginal`` on the MT pass hides the partner, so the model cannot represent an interaction at all
    (``cell_rank`` is exactly 0).

    Block training has its own per-position form of this, ``--block_mask_wt/_mt`` (the probability a head reads a site masked).
    """
    v = hp.get(f'mask_strategy_{pass_type}', None)
    return None if v in (None, 'none') else v


def _per_pass(mask_strategy, pass_type: str) -> Optional[str]:
    """``mask_strategy`` as ``forward_batch`` / ``forward_cycle`` take it: one strategy for both passes, or a dict {'wt': ..., 'mt': ...}."""
    return mask_strategy.get(pass_type) if isinstance(mask_strategy, dict) else mask_strategy


class CalibrationHead(nn.Module):
    """
    Scales and biases raw log-likelihood ratios: ``y_cal = scale * y_raw + bias``.

    With ``per_mutation``, the bias is ``bias * n_mut`` instead: one bias per mutated position rather than one per
    item. The LLR sum the head calibrates is itself a sum over the item's positions, so a constant offset per
    position is the form that keeps a double's calibration consistent with its two singles - a single scalar bias
    makes a double's prediction sit one bias BELOW the sum of its singles (measured at 0.1065 kcal/mol
    empirically: L_AB - L_A - L_B = -b).
    """
    def __init__(self, init_scale: float | None = 1/3, init_bias: float | None = 0.0, *, min_scale: float = 1e-4, beta: float = 1.0, max_scale: float | None = None, requires_grad: bool = True, per_mutation: bool = False):
        super().__init__()
        self.use_scale = True
        self.scale_ref = None          # set by MSRModel when --tie_mt_scale: a _ScaleSource on the WT head
        if init_scale is None:
            self.use_scale = False
            init_scale = 1.0
        else:
            init_scale = float(init_scale)
            
        target = max(init_scale - min_scale, 1e-12)
        raw_init = self._inv_softplus(torch.tensor(target, dtype=torch.float32), beta=beta)
        self.raw_scale = nn.Parameter(raw_init, requires_grad=requires_grad)

        if init_bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32), requires_grad=requires_grad)

        self.min_scale, self.beta, self.max_scale = float(min_scale), float(beta), float(max_scale) if max_scale is not None else None
        self.per_mutation = bool(per_mutation)

    @staticmethod
    def _inv_softplus(y: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        by = beta * y
        out = torch.empty_like(y)
        large = by > 20.0
        out[large] = by[large]                               
        out[~large] = torch.log(torch.expm1(by[~large]))
        return out / beta

    @property
    def scale(self) -> torch.Tensor:
        """Strictly positive calibration slope via softplus parameterization (or shared WT scale)."""
        if self.scale_ref is not None:
            return self.scale_ref.scale
        s = F.softplus(self.raw_scale, beta=self.beta) + self.min_scale
        return torch.clamp(s, max=self.max_scale) if self.max_scale is not None else s

    def bias_for(self, n_mut: torch.Tensor | None = None):
        """
        The bias this head adds to an item, which is ``bias * n_mut`` for a per-mutation head.

        Anything that INVERTS the calibration has to go through this too - training's teacher-forcing label is
        de-calibrated as ``(label - bias_for(n_mut)) / scale`` - which is why it is a method and not inlined.
        """
        if self.bias is None:
            return 0.0
        if not self.per_mutation:
            return self.bias
        if n_mut is None:
            raise AssertionError("per_mutation calibration needs n_mut (the item's mutated-position count); "
                                 "calling it without one would silently apply a single mutation's bias to a double.")
        return self.bias * n_mut.to(self.bias.dtype)

    def forward(self, y_raw: torch.Tensor, n_mut: torch.Tensor | None = None) -> torch.Tensor:
        """Apply affine calibration ``scale * y_raw + bias_for(n_mut)``."""
        s = 1.0 if not self.use_scale else self.scale
        return y_raw * s + self.bias_for(n_mut)

    def set_parameters(self, scale: Optional[float] = None, bias: Optional[float] = None) -> None:
        """Override affine calibration parameters in-place (detaches ``scale_ref`` if ``scale`` is set)."""
        if scale is not None:
            s_val = float(scale)
            if not torch.isfinite(torch.tensor(s_val)) or s_val <= 0.0:
                raise ValueError(f"Calibration scale must be finite and strictly positive, got {scale!r}.")
            if s_val < self.min_scale:
                raise ValueError(f"Calibration scale {s_val} is below min_scale ({self.min_scale}).")
            if self.max_scale is not None and s_val > self.max_scale:
                raise ValueError(f"Calibration scale {s_val} exceeds max_scale ({self.max_scale}).")
            self.scale_ref = None
            self.use_scale = True
            target = max(s_val - self.min_scale, 1e-12)
            raw = self._inv_softplus(
                torch.tensor(target, dtype=self.raw_scale.dtype, device=self.raw_scale.device),
                beta=self.beta,
            )
            with torch.no_grad():
                self.raw_scale.copy_(raw)
        if bias is not None:
            b_val = float(bias)
            if not torch.isfinite(torch.tensor(b_val)):
                raise ValueError(f"Calibration bias must be finite, got {bias!r}.")
            if self.bias is None:
                self.bias = nn.Parameter(
                    torch.tensor(b_val, dtype=self.raw_scale.dtype, device=self.raw_scale.device),
                    requires_grad=self.raw_scale.requires_grad,
                )
            else:
                with torch.no_grad():
                    self.bias.fill_(b_val)


class MLPProbeHead(nn.Module):
    """Randomly initialized 2-layer MLP regression probe over ESM3 final transformer embeddings.

    Replaces ESM3's pretrained ``output_heads.sequence_head`` log-odds readout with a learned
    ``LayerNorm(d_model) -> Linear(d_model, hidden_dim) -> GELU -> LayerNorm(hidden_dim) -> Linear(hidden_dim, output_dim)``
    head so the exact same downstream LLR differencing (``out[mut] - out[wt]``), Tobit loss, ListMLE loss,
    and inference pipelines can compare native LM log-odds against a learned regression head cleanly.
    """
    def __init__(self, d_model: int, output_dim: int = 64, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Project final transformer embeddings in fp32 to per-residue amino-acid scores."""
        return self.net(embeddings.float())


class SigmoidRangeHead(nn.Module):
    """Learnable monotonic sigmoid head mapping post-calibration, pre-Tobit absolute dG into ``(lo, hi)``.

    Computes ``lo + (hi - lo) * sigmoid(slope * (z - center))`` with strictly positive
    ``slope = softplus(raw_slope) + min_slope``. Initialized with an identity tangent at the midpoint
    (``center = 0.5 * (lo + hi)``, ``slope = 4 / (hi - lo)`` so ``g(center) = center`` and ``g'(center) = 1``).
    Routing predictions through this head before Tobit NLL lets the upstream model keep an unbounded
    latent dynamic range when the sigmoid head is removed at inference.
    """
    def __init__(self, lo: float = -1.0, hi: float = 5.0, *, min_slope: float = 1e-3, requires_grad: bool = True):
        super().__init__()
        lo, hi = float(lo), float(hi)
        if hi <= lo:
            raise ValueError(f"SigmoidRangeHead requires hi > lo, got lo={lo}, hi={hi}")
        self.lo = lo
        self.hi = hi
        self.min_slope = float(min_slope)
        init_slope = 4.0 / (hi - lo)
        init_center = 0.5 * (lo + hi)
        target = max(init_slope - self.min_slope, 1e-12)
        raw_init = CalibrationHead._inv_softplus(torch.tensor(target, dtype=torch.float32))
        self.raw_slope = nn.Parameter(raw_init, requires_grad=requires_grad)
        self.center = nn.Parameter(torch.tensor(init_center, dtype=torch.float32), requires_grad=requires_grad)

    @property
    def slope(self) -> torch.Tensor:
        return F.softplus(self.raw_slope) + self.min_slope

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map latent absolute dG ``z`` monotonically into ``(lo, hi)``."""
        dtype = z.dtype if z.dtype in (torch.float32, torch.float64) else torch.float32
        zf = z.to(dtype)
        s = self.slope.to(device=zf.device, dtype=dtype)
        c = self.center.to(device=zf.device, dtype=dtype)
        return self.lo + (self.hi - self.lo) * torch.sigmoid(s * (zf - c))

    def summary(self) -> dict:
        """Return a JSON-serializable dict describing the learned sigmoid parameters."""
        return {
            'kind': 'sigmoid_range',
            'lo': float(self.lo),
            'hi': float(self.hi),
            'slope': float(self.slope.detach().item()),
            'center': float(self.center.detach().item()),
        }

    def numpy_fn(self):
        """Return a vectorized NumPy callable matching :meth:`forward` for offline rescoring."""
        import numpy as np
        lo, hi = float(self.lo), float(self.hi)
        slope = float(self.slope.detach().item())
        center = float(self.center.detach().item())

        def g(z):
            x = np.clip(slope * (np.asarray(z, dtype=np.float64) - center), -60.0, 60.0)
            return lo + (hi - lo) / (1.0 + np.exp(-x))

        return g
    

def native_cond_mt_batch(batch: dict) -> dict:
    """Return ``batch`` with the MT pass's sequence replaced by the WT pass's on native_cond rows.

    A mutant-background library's ``mt_sequence_tokens`` carries the background mutation AND the scored mutation, so
    it is two steps from the true wild type. The MT head's task on those items is the conditional effect from the
    LIBRARY'S starting sequence, so it must see the WT pass's input (the background), not the fully mutated one; the
    remaining sequence/structure mismatch is exactly the MT head's domain. Rows of any other subset, and the input
    dict, are untouched.
    """
    st = batch.get('subset_type')
    mt_seq, wt_seq = batch.get('mt_sequence_tokens'), batch.get('wt_sequence_tokens')
    if st is None or mt_seq is None or wt_seq is None:
        return batch
    nc = torch.as_tensor([t == 'native_cond' for t in st], device=mt_seq.device)
    if not bool(nc.any()):
        return batch
    out = dict(batch)
    seq = mt_seq.clone()
    seq[nc] = wt_seq[nc]
    out['mt_sequence_tokens'] = seq
    return out


_NATIVE_BG_POS_RE = re.compile(r'_[A-Z](\d+)[A-Z]$')


def mask_native_cond_structure_batch(batch: dict) -> dict:
    """Mask the VQ-VAE ``structure_tokens`` at the background mutation site on ``native_cond`` rows.

    A mutant-background library (e.g. ``2KT8_G54S``) carries the wild-type PDB backbone and VQ-VAE structure token at
    position 54 even though the background sequence already has S54. Masking ``structure_tokens[..., pos]`` with
    ``C.STRUCTURE_MASK_TOKEN`` (4096) prevents the frozen structure track from asserting wild-type sidechain packing
    at the substituted background site.
    """
    st = batch.get('subset_type')
    struct_tok = batch.get('structure_tokens')
    pdb_list = batch.get('pdb')
    if st is None or struct_tok is None or pdb_list is None:
        return batch
    nc_indices = [r for r, t in enumerate(st) if t == 'native_cond']
    if not nc_indices:
        return batch
    mask_tok = int(C.STRUCTURE_MASK_TOKEN)
    L = struct_tok.shape[-1]
    new_struct = None
    for r in nc_indices:
        code = pdb_list[r] if isinstance(pdb_list, (list, tuple)) and r < len(pdb_list) else (pdb_list if isinstance(pdb_list, str) else '')
        m = _NATIVE_BG_POS_RE.search(str(code))
        if m is not None:
            bg_pos = int(m.group(1))
            if 0 <= bg_pos < L:
                if new_struct is None:
                    new_struct = struct_tok.clone()
                new_struct[r, ..., bg_pos] = mask_tok
    if new_struct is None:
        return batch
    out = dict(batch)
    out['structure_tokens'] = new_struct
    return out


def combine_predictions(wt, mt, epistasis_weight: float = 0.5):
    """
    How the WT (additive) and MT (mutant-context) heads become the reported prediction:
    ``(1 - epistasis_weight) * wt + epistasis_weight * mt`` (``0.5 * wt + 0.5 * mt`` at the default ``0.5``).

    Trained against the measured ddG at ``epistasis_weight=0.5``, this makes MT learn ``2 * ddG - wt``: each head produces a
    TOTAL ddG-like prediction, which is what the per-position LLR sum it computes actually is, and the ensemble blends the two.
    At inference time, ``epistasis_weight`` (lambda) acts as an assay-adaptation knob trading additive main effects against
    mutant-context epistasis.
    """
    w = float(epistasis_weight)
    if w == 0.5:
        return 0.5 * wt + 0.5 * mt
    return (1.0 - w) * wt + w * mt


class MSRModel(ESM3PredictorBase):
    """ 
    ESM-Mutant Stability Ranker (ESM-MSR) Model.
    
    Wraps an ESM3 model with Parameter-Efficient Fine-Tuning (PEFT) adapters to predict 
    protein stability scores (e.g., ddG). Supports dual (WT + MT) and fused (one shared) adapters.
    """
    def __init__(
            self, lora_config: dict, shared_scale_init: float | None = None,
            shared_bias_init: float | None = None, inference_mode: bool = False, log_likelihood: bool = False,
            use_plddt: bool = False, default_plddt_one: bool = False, plddt_mode: Optional[str] = None,
            sequence_only: bool = False, quaternary_mode: str = 'single_chain', model_dtype: torch.dtype = torch.bfloat16, 
            adapter_mode: str = 'dual', lora_mode: str = 'ensemble', strict_loading: bool = True,
            combined_mode: str = 'mean', per_mutation_bias: bool = True, tie_mt_scale: bool = False,
            native_cond_mt_input: bool = False, mask_native_cond_struct: bool = False,
            fused_antisymmetric: bool = False, epistasis_weight: float = 0.5,
            disable_calibration: bool = False,
            backbone: str = DEFAULT_BACKBONE,
            base_model: Optional[nn.Module] = None,
            mlp_head: bool = False, mlp_hidden_dim: int = 512,
            mlp_raw_output: bool = False, freeze_backbone: bool = False, mlp_antisym_diff: bool = False,
            sigmoid_range: Optional[tuple[float, float]] = None,
            residual_mt_lora: bool = False
        ):
        if (combined_mode or 'mean') != 'mean':
            raise AssertionError(f"combined_mode {combined_mode!r} was removed: the reported prediction is the mean of the two heads.")
        if lora_mode != 'ensemble':
            raise AssertionError(f"lora_mode {lora_mode!r} was removed: the MT head is always an ensemble partner of the WT head.")
        if mlp_antisym_diff:
            mlp_head = True
            mlp_raw_output = True
        if freeze_backbone:
            if not mlp_head:
                raise ValueError("freeze_backbone=True requires mlp_head=True so there are trainable readout parameters.")
            adapter_mode = 'fused'
        if residual_mt_lora and adapter_mode != 'dual':
            raise AssertionError(f"residual_mt_lora=True requires adapter_mode='dual', got {adapter_mode!r}")
        # --native_cond_for_mt: the MT pass reads the WT pass's sequence on native_cond rows (native_cond_mt_batch). A
        # property of the trained model, not of the label alone: a run that only excludes those items keeps the
        # ordinary MT input.
        self.native_cond_mt_input = bool(native_cond_mt_input)
        self.mask_native_cond_struct = bool(mask_native_cond_struct)
        self.fused_antisymmetric = bool(fused_antisymmetric)
        self.epistasis_weight = float(epistasis_weight)
        self.disable_calibration = bool(disable_calibration)
        self.mlp_head = bool(mlp_head)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.mlp_raw_output = bool(mlp_raw_output)
        self.mlp_antisym_diff = bool(mlp_antisym_diff)
        self.freeze_backbone = bool(freeze_backbone)
        self.residual_mt_lora = bool(residual_mt_lora)
        self._frozen_emb_cache: Dict[Any, torch.Tensor] = {}
        resolved_backbone = resolve_backbone(backbone)
        self._grad_checkpointing = (resolved_backbone == 'esmc_6b') and (not inference_mode)
        self._preserve_bf16_frozen_base = (
            resolved_backbone == 'esmc_6b'
            and model_dtype == torch.float32
            and not inference_mode
        )
        if base_model is None:
            logging.info(f"Initializing Base Model ({resolved_backbone})...")
            use_flash = bool(torch.cuda.is_available() and not (inference_mode and model_dtype == torch.float32))
            base_esm = load_backbone_model(
                resolved_backbone,
                use_flash_attn=use_flash,
                bf16_transformer_linears=(self._preserve_bf16_frozen_base or model_dtype == torch.bfloat16),
            )
        else:
            logging.info(f"Using injected Base Model ({resolved_backbone})...")
            base_esm = base_model
        if not self._preserve_bf16_frozen_base:
            base_esm.to(model_dtype)
        super().__init__(esm_model=base_esm, backbone=resolved_backbone)
        
        self.plddt_mode = resolve_plddt_mode(plddt_mode=plddt_mode, default_plddt_one=default_plddt_one, use_plddt=use_plddt, default='zero')
        self.quaternary_mode, self.log_likelihood, self.dtype = quaternary_mode, log_likelihood, model_dtype
        self.use_plddt = (self.plddt_mode == 'infer')
        self.default_plddt_one = (self.plddt_mode == 'one')
        self.sequence_only = bool(sequence_only) or bool(self._is_esmc)
        self.adapter_mode, self.lora_mode = adapter_mode, lora_mode
        self.strict_loading = strict_loading
        
        # 1. Initialize Calibration
        if shared_scale_init is not None or shared_bias_init is not None:
            cal_kw = dict(init_scale=shared_scale_init, init_bias=shared_bias_init,
                          requires_grad=not inference_mode, per_mutation=per_mutation_bias)
            if self.adapter_mode == 'fused':
                self.calibration_head_fused = CalibrationHead(**cal_kw)
            else:
                self.calibration_head_wt = CalibrationHead(**cal_kw)
                self.calibration_head_mt = CalibrationHead(**cal_kw)
                if tie_mt_scale:
                    # The MT head shares the WT's SCALE (its own is unused and frozen) but keeps its own bias.
                    self.calibration_head_mt.scale_ref = _ScaleSource(self.calibration_head_wt)
                    self.calibration_head_mt.raw_scale.requires_grad_(False)

        if sigmoid_range is not None:
            self.sigmoid_head: Optional[SigmoidRangeHead] = SigmoidRangeHead(
                lo=float(sigmoid_range[0]),
                hi=float(sigmoid_range[1]),
                requires_grad=not inference_mode,
            )
        else:
            self.sigmoid_head = None
        
        # 1b. Optional randomly-initialized MLP regression probe head (replaces pretrained sequence_head)
        if self.mlp_head:
            seq_head = base_esm.output_heads.sequence_head
            d_model = int(seq_head[0].in_features)
            out_dim = 1 if self.mlp_antisym_diff else int(seq_head[-1].out_features)
            seed = lora_config.get('seed', None)
            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            if self.adapter_mode == 'fused':
                self.mlp_head_fused = MLPProbeHead(d_model, out_dim, self.mlp_hidden_dim)
            else:
                self.mlp_head_wt = MLPProbeHead(d_model, out_dim, self.mlp_hidden_dim)
                self.mlp_head_mt = MLPProbeHead(d_model, out_dim, self.mlp_hidden_dim)
            # Bypassed sequence_head must not carry unused LoRA parameters
            lora_config = copy.deepcopy(lora_config)
            for sub_key in ('wt_config', 'mt_config'):
                if isinstance(lora_config.get(sub_key), dict):
                    lora_config[sub_key]['incl_sequence_head'] = False
            if 'incl_sequence_head' in lora_config:
                lora_config['incl_sequence_head'] = False

        # 2. Add LoRAs using config (skipped when --freeze_backbone keeps ESM3 100% frozen)
        self.lora_config = lora_config
        if self.freeze_backbone:
            logging.info("Frozen-backbone mode (--freeze_backbone): skipping LoRA injection; freezing entire ESM3 backbone.")
            for param in self.model.parameters():
                param.requires_grad = False
            self.peft_fused = self.model
            self.wt_adapter_name = self.mt_adapter_name = "frozen"
        else:
            logging.info(f"Injecting Adapters (Mode: {self.adapter_mode.upper()} | Strategy: {self.lora_mode.upper()})...")
            self.add_loras_to_esm3(**self.lora_config)
        
        # 3. Handle structure encoder dtype constraints
        if hasattr(self.model, 'base_model') and hasattr(self.model.base_model, '_structure_encoder'):
            self.model.base_model._structure_encoder.to(torch.float32)
        elif hasattr(self.model, '_structure_encoder'):
            self.model._structure_encoder.to(torch.float32)

        # 3b. Re-share the structure encoder across adapters (dual mode only).
        # The MT copy is dead weight — it is never used for scoring — and
        # wastes VRAM. The structure encoder is a child module (not a
        # parameter), so it is NOT covered by the parameter re-share in
        # add_loras_to_esm3. Pointing the MT reference at the WT module
        # Pointing the MT reference at the WT module makes it a single shared copy.
        # Verified numerically lossless (max |delta pred| == 0.0).
        if self.adapter_mode == 'dual' and not self.residual_mt_lora:
            wt_se = getattr(getattr(self.model, 'base_model', None), '_structure_encoder', None)
            mt_base = getattr(self.peft_mt, 'base_model', None)
            if wt_se is not None and mt_base is not None:
                mt_base._structure_encoder = wt_se

        # 4. Optional freezing for strict inference
        if inference_mode:
            for name, p in self.named_parameters():
                if 'lora' in name or 'peft' in name or 'mlp_head' in name: p.requires_grad = False

        # 5. Log final model statistics
        self._log_trainable_parameters()

    def _num_transformer_blocks(self) -> int:
        """Number of transformer blocks in the active backbone (48 for ESM3, 36 for ESMC-600M, 30 for ESMC-300M)."""
        cur = getattr(self, 'model', None)
        for _ in range(3):
            if cur is None:
                break
            tr = getattr(cur, 'transformer', None)
            if tr is not None and hasattr(tr, 'blocks'):
                return len(tr.blocks)
            cur = getattr(cur, 'base_model', None) or getattr(cur, 'model', None)
        return BACKBONE_NUM_BLOCKS.get(resolve_backbone(getattr(self, 'backbone', DEFAULT_BACKBONE)), 48)

    def _create_lora_config(self, kwargs_dict: dict) -> LoraConfig:
        """Helper to dynamically construct a LoraConfig dictionary and object."""
        lora_rank = kwargs_dict.get('lora_rank', 6)
        lora_alpha = kwargs_dict.get('lora_alpha', 12)
        lora_dropout = kwargs_dict.get('lora_dropout', 0.15)
        target_mode = kwargs_dict.get('target_mode', 'expanded')
        last_n_layers = kwargs_dict.get('last_n_layers', 0)
        incl_structure_encoder = kwargs_dict.get('incl_structure_encoder', False)
        incl_sequence_head = kwargs_dict.get('incl_sequence_head', False)

        TOTAL_BLOCKS = self._num_transformer_blocks()
        targets = []
        if target_mode == "baseline": targets.append(r"(?:attn|geom_attn)\.layernorm_qkv\.1")
        elif target_mode == "qkv_outproj": targets.extend([r"(?:attn|geom_attn)\.layernorm_qkv\.1", r"(?:attn|geom_attn)\.out_proj"])
        elif target_mode == "ffn": targets.extend([r"ffn\.1", r"ffn\.3"])
        elif target_mode == "ffn_outproj": targets.extend([r"(?:attn|geom_attn)\.out_proj", r"ffn\.1", r"ffn\.3"])
        elif target_mode == "expanded": targets.extend([r"(?:attn|geom_attn)\.layernorm_qkv\.1", r"ffn\.1", r"ffn\.3"])
        elif target_mode == "all": targets.extend([r"(?:attn|geom_attn)\.layernorm_qkv\.1", r"(?:attn|geom_attn)\.out_proj", r"ffn\.1", r"ffn\.3"])
        else: raise ValueError(f"Unknown target_mode: {target_mode}")

        target_pattern = "|".join(targets)
        block_pattern = r"\d+" if last_n_layers <= 0 or last_n_layers >= TOTAL_BLOCKS else f"({'|'.join([str(i) for i in range(TOTAL_BLOCKS - last_n_layers, TOTAL_BLOCKS)])})"
        base_regex = f".*(?:transformer|structure_encoder)\\.(?:blocks|layers)\\.{block_pattern}\\.({target_pattern})$" if incl_structure_encoder else f"^(?!.*structure_encoder).*transformer\\.blocks\\.{block_pattern}\\.({target_pattern})$"
        # Matches both ESM3's `output_heads.sequence_head.(0|3)` and ESMC's top-level `sequence_head.(0|3)`.
        seq_head_regex = r"(?:(?:^|.*\.)(?:output_heads\.)?sequence_head\.(?:0|3))$"
        target_modules_regex = f"(?:{base_regex})|{seq_head_regex}" if incl_sequence_head else base_regex

        config_dict = {
            "target_modules": target_modules_regex, 
            "lora_dropout": lora_dropout, 
            "lora_alpha": lora_alpha, 
            "r": lora_rank, 
            "use_rslora": True, 
            "bias": "none"
        }
        return LoraConfig(**config_dict)

    def add_loras_to_esm3(self, **kwargs):
        """
        Instantiates PEFT LoRA adapters for the ESM3 model. 
        Supports independent instantiation of WT and MT adapters using nested 
        'wt_config' and 'mt_config' dictionaries inside the primary config.
        """
        seed, dtype = kwargs.get('seed', None), kwargs.get('dtype', self.dtype)
        for param in self.model.parameters(): param.requires_grad = False
        
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

        if self.adapter_mode == 'dual' and getattr(self, 'residual_mt_lora', False):
            wt_kwargs = kwargs.get('wt_config', kwargs)
            mt_kwargs = kwargs.get('mt_config', kwargs)
            wt_config = self._create_lora_config(wt_kwargs)
            mt_config = self._create_lora_config(mt_kwargs)

            logging.info("--- Residual Composed Dual Adapter Configuration (WT + MT on single PeftModel) ---")
            logging.info(f" WT Adapter  | Rank: {wt_config.r:2} | Alpha: {wt_config.lora_alpha:2} | Dropout: {wt_config.lora_dropout}")
            logging.info(f" MT Residual | Rank: {mt_config.r:2} | Alpha: {mt_config.lora_alpha:2} | Dropout: {mt_config.lora_dropout}")

            self.peft_composed = get_peft_model(self.model, wt_config, adapter_name="wt_adapter")
            self.peft_composed.add_adapter("mt_adapter", mt_config)
            self.peft_composed = self.peft_composed.to(dtype)
            _set_active_adapters(self.peft_composed, ["wt_adapter"])

            self.wt_adapter_name = "wt_adapter"
            self.mt_adapter_name = "mt_adapter"
            self.peft_wt = self.peft_composed
            self.peft_mt = _ComposedAdapterView(self.peft_composed, ["wt_adapter", "mt_adapter"])
            self.model = self.peft_composed
            peft_models = [self.peft_composed]

        elif self.adapter_mode == 'dual':
            wt_kwargs = kwargs.get('wt_config', kwargs)
            mt_kwargs = kwargs.get('mt_config', kwargs)
            
            wt_config = self._create_lora_config(wt_kwargs)
            mt_config = self._create_lora_config(mt_kwargs)
            
            logging.info("--- Dual Adapter Configuration ---")
            logging.info(f" WT Adapter | Rank: {wt_config.r:2} | Alpha: {wt_config.lora_alpha:2} | Dropout: {wt_config.lora_dropout}")
            logging.info(f" MT Adapter | Rank: {mt_config.r:2} | Alpha: {mt_config.lora_alpha:2} | Dropout: {mt_config.lora_dropout}")
            logging.debug(f" Target Regex (WT): {wt_config.target_modules}")
            
            # Share every frozen nn.Parameter object by identity during deepcopy so dual-adapter wrapping
            # allocates zero extra base-weight RAM and nn.Module.to(device) moves the frozen backbone ONCE.
            memo = {id(p): p for p in self.model.parameters()}
            base_mt = copy.deepcopy(self.model, memo)

            self.peft_wt = get_peft_model(self.model, wt_config, adapter_name="wt_adapter")
            self.peft_mt = get_peft_model(base_mt, mt_config, adapter_name="mt_adapter")
            if getattr(self, "_preserve_bf16_frozen_base", False):
                # Keep frozen bf16 transformer Linears in bf16; cast only trainable LoRA params to dtype (fp32).
                for pm in (self.peft_wt, self.peft_mt):
                    for n, p in pm.named_parameters():
                        if "lora_" in n or "dora_" in n:
                            p.data = p.data.to(dtype)
            else:
                self.peft_wt = self.peft_wt.to(dtype)
                self.peft_mt = self.peft_mt.to(dtype)

            # Ensure frozen parameter storage sharing remains intact after any dtype conversion.
            def _clean_peft_name(n: str) -> str:
                return n.replace("base_model.model.", "").replace(".base_layer.", ".").replace(".original_module.", ".")

            wt_base_params = {_clean_peft_name(n): p for n, p in self.peft_wt.named_parameters() if "lora_" not in n and "dora_" not in n}
            for name_mt, p_mt in self.peft_mt.named_parameters():
                if "lora_" not in name_mt and "dora_" not in name_mt:
                    clean_name = _clean_peft_name(name_mt)
                    if clean_name in wt_base_params and p_mt is not wt_base_params[clean_name]:
                        p_mt.data = wt_base_params[clean_name].data
            
            self.wt_adapter_name = "wt_adapter"
            self.mt_adapter_name = "mt_adapter"
            
            peft_models = [self.peft_wt, self.peft_mt]
            
            # Maintain self.model pointing to peft_wt for backwards compatibility
            self.model = self.peft_wt

        elif self.adapter_mode == 'fused':
            mt_kwargs = kwargs.get('mt_config', kwargs)

            config = self._create_lora_config(mt_kwargs)

            logging.info("--- Fused Adapter Configuration ---")
            logging.info(f" Fused Adapter | Rank: {config.r:2} | Alpha: {config.lora_alpha:2} | Dropout: {config.lora_dropout}")
            logging.debug(f" Target Regex: {config.target_modules}")
            
            self.peft_fused = get_peft_model(self.model, config)
            if getattr(self, "_preserve_bf16_frozen_base", False):
                for n, p in self.peft_fused.named_parameters():
                    if "lora_" in n or "dora_" in n:
                        p.data = p.data.to(dtype)
            else:
                self.peft_fused = self.peft_fused.to(dtype)
            self.wt_adapter_name = self.mt_adapter_name = list(self.peft_fused.peft_config.keys())[0]
            
            peft_models = [self.peft_fused]
            self.model = self.peft_fused

        # Apply requires_grad correctly via independent PEFT wrappers
        for pm in peft_models:
            for name, param in pm.named_parameters():
                if "lora" in name.lower() or "dora" in name.lower(): param.requires_grad = True

    def freeze_wt_adapter(self) -> None:
        """Freeze wt_adapter and calibration_head_wt and remove stochastic WT LoRA dropout."""
        from peft.tuners.tuners_utils import BaseTunerLayer
        n_frozen = 0
        for name, param in self.named_parameters():
            if self.wt_adapter_name in name or 'calibration_head_wt' in name:
                param.requires_grad = False
                n_frozen += 1
        peft_root = getattr(self, 'peft_composed', getattr(self, 'peft_wt', self.model))
        for mod in peft_root.modules():
            if isinstance(mod, BaseTunerLayer) and hasattr(mod, 'lora_dropout') and self.wt_adapter_name in mod.lora_dropout:
                mod.lora_dropout[self.wt_adapter_name] = nn.Identity()
        logging.info(f"Frozen WT adapter + calibration head ({n_frozen} parameter tensors frozen; WT LoRA dropout disabled).")

    def _log_trainable_parameters(self):
        """Helper to print total and trainable parameter counts grouped by module."""
        trainable_params, all_param = 0, 0
        group_counts = defaultdict(lambda: {"trainable": 0, "all": 0})
        seen_ids = set()
        
        for name, param in self.named_parameters():
            ptr = param.data.data_ptr()
            if ptr in seen_ids: continue
            seen_ids.add(ptr)

            num_params = param.numel()
            all_param += num_params
            
            # Categorize the parameter robustly using injected PEFT adapter names
            if "wt_adapter" in name: group = "WT Adapter"
            elif "mt_adapter" in name: group = "MT Adapter"
            elif "default" in name and ("lora" in name or "dora" in name): group = "Fused Adapter"
            elif "mlp_head" in name: group = "MLP Probe Heads"
            elif "calibration" in name: group = "Calibration Heads"
            elif "layernorm" in name.lower() or "norm" in name.lower(): group = "LayerNorms"
            else: group = f"Base Model ({getattr(self, 'backbone', DEFAULT_BACKBONE)})"

            group_counts[group]["all"] += num_params
            
            if param.requires_grad:
                trainable_params += num_params
                group_counts[group]["trainable"] += num_params

        logging.info("\n--- Parameter Count Summary ---")
        for group, counts in group_counts.items():
            if counts["trainable"] > 0 or group.endswith("Adapter") or group == "Calibration Heads":
                logging.info(f" {group:<25} | Trainable: {counts['trainable']:>12,d} | Total: {counts['all']:>12,d}")
        
        pct = 100 * trainable_params / all_param if all_param > 0 else 0
        logging.info("-" * 65)
        logging.info(f" TOTAL                     | Trainable: {trainable_params:>12,d} | Total: {all_param:>12,d} ({pct:.4f}%)")
        logging.info("-------------------------------\n")

    def load_lora_weights(self, checkpoint_path: Union[str, Dict[str, str]], load_wt_only: bool = False):
        """
        Intelligently loads LoRA weights, supporting dynamic remapping for independent configurations.
        """
        logging.info("\n=== Loading LoRA Checkpoint(s) ===")
        if isinstance(checkpoint_path, dict):
            logging.info(f"Multi-Checkpoint Mode Triggered. Targets: {list(checkpoint_path.keys())}")
        else:
            logging.info(f"Single Checkpoint Path: {checkpoint_path}")

        my_keys = dict(self.named_parameters())
        new_state_dict = {}
        
        # Track if we encounter MT weights while in load_wt_only mode
        mt_weights_skipped = 0 

        def extract_core(k: str):
            """
            Strips out all nested Lightning and PEFT wrappers to return 
            the clean architectural path + adapter type.
            """
            # 1. Identify adapter type
            adapter = 'unknown'
            if 'wt_adapter' in k or 'calibration_head_wt' in k or 'mlp_head_wt' in k: adapter = 'wt'
            elif 'mt_adapter' in k or 'calibration_head_mt' in k or 'mlp_head_mt' in k: adapter = 'mt'
            elif 'default' in k or 'calibration_head_fused' in k or 'mlp_head_fused' in k: adapter = 'default'
                
            # 2. Normalize adapter names
            k = k.replace('wt_adapter', '<ADAPT>').replace('mt_adapter', '<ADAPT>').replace('default', '<ADAPT>')
            k = k.replace('calibration_head_wt', 'calibration_head_<ADAPT>')
            k = k.replace('calibration_head_mt', 'calibration_head_<ADAPT>')
            k = k.replace('calibration_head_fused', 'calibration_head_<ADAPT>')
            k = k.replace('mlp_head_wt', 'mlp_head_<ADAPT>')
            k = k.replace('mlp_head_mt', 'mlp_head_<ADAPT>')
            k = k.replace('mlp_head_fused', 'mlp_head_<ADAPT>')
            
            # 3. Strip PEFT namespace injections
            k = k.replace('peft_wt.', '').replace('peft_mt.', '').replace('peft_fused.', '').replace('peft_composed.', '')
            
            # 4. Strip nested model/base_model wrappers (handles arbitrary Lightning/PEFT nesting)
            k = re.sub(r'^(model\.|base_model\.)+', '', k)
            
            # 5. Clean up PEFT's internal module renaming
            k = k.replace('.base_layer.', '.').replace('.original_module.', '.')
            
            # 6. Final safety strip in case PEFT exposed another base_model prefix
            k = re.sub(r'^(model\.|base_model\.)+', '', k)
            
            return k, adapter

        # Build a reverse-lookup map of our target model parameters
        my_core_map = defaultdict(list)
        for my_key in my_keys.keys():
            core, adapter = extract_core(my_key)
            my_core_map[(core, adapter)].append(my_key)

        def process_state_dict(state_dict, override_target=None):
            nonlocal mt_weights_skipped
            
            for ckpt_key, tensor in state_dict.items():
                # Allow auxiliary components and unfrozen LayerNorms through
                if not any(x in ckpt_key.lower() for x in ['lora', 'dora', 'calibration_head', 'mlp_head', 'sigmoid_head', 'norm']):
                    continue
                if 'sigmoid_head' in ckpt_key.lower() and getattr(self, 'sigmoid_head', None) is None:
                    continue

                core, ckpt_adapter = extract_core(ckpt_key)
                
                # Apply forced overrides for dictionary-based checkpoint loading
                if override_target:
                    if override_target in ['shared', 'base']: ckpt_adapter = 'unknown'
                    elif override_target == 'wt_adapter': ckpt_adapter = 'wt'
                    elif override_target == 'mt_adapter': ckpt_adapter = 'mt'

                # Intercept MT adapters if we are only loading WT
                if load_wt_only and ckpt_adapter == 'mt':
                    mt_weights_skipped += 1
                    continue

                # Determine which internal adapters should receive this checkpoint weight
                targets = []
                if ckpt_adapter == 'default':
                    if self.adapter_mode == 'dual': targets.extend(['wt', 'mt'])
                    else: targets.append('default')
                elif ckpt_adapter == 'wt':
                    targets.append('wt' if self.adapter_mode == 'dual' else 'default')
                elif ckpt_adapter == 'mt':
                    if self.adapter_mode == 'dual': targets.append('mt')
                else:
                    targets.append('unknown')

                # Map the weights
                mapped = False
                for target in targets:
                    for my_target_key in my_core_map.get((core, target), []):
                        new_state_dict[my_target_key] = tensor.clone()
                        mapped = True
                
                if not mapped:
                    new_state_dict[ckpt_key] = tensor # fallback for PyTorch to gracefully drop/warn

        def _load_single_checkpoint(path: str) -> dict:
            """Handles seamless loading for both .safetensors and .ckpt formats."""
            if not os.path.exists(path):
                raise FileNotFoundError(f"LoRA checkpoint file does not exist at: {path}")

            if path.endswith('.safetensors'):
                try:
                    from safetensors.torch import load_file
                    return load_file(path, device='cpu')
                except ImportError:
                    raise NotImplementedError(
                        "The 'safetensors' library is required to load this checkpoint. "
                        "Please install it via 'pip install safetensors'."
                    )
                except Exception as e:
                    raise RuntimeError(f"Failed to parse safetensors file. Ensure the file is not corrupted. Error: {e}")
            else:
                try:
                    # weights_only=True blocks execution of malicious pickle payloads.
                    ckpt = torch.load(path, map_location='cpu', weights_only=True)
                    return ckpt.get('state_dict', ckpt)
                except Exception as e:
                    raise RuntimeError(f"Failed to load PyTorch .ckpt file. Error: {e}")

        # Process the checkpoints
        if isinstance(checkpoint_path, str):
            state_dict = _load_single_checkpoint(checkpoint_path)
            process_state_dict(state_dict)
        elif isinstance(checkpoint_path, dict):
            for adapter_target, path in checkpoint_path.items():
                state_dict = _load_single_checkpoint(path)
                process_state_dict(state_dict, override_target=adapter_target)

        if load_wt_only and mt_weights_skipped > 0:
            logging.warning("\n--- Partial Load Triggered ---")
            logging.warning(f"Detected {mt_weights_skipped} mutant (MT) adapter weights in the checkpoint.")
            logging.warning("Because 'load_wt_only=True' was specified, these MT weights have been intentionally discarded.")

        # Execute Load & Track Outcomes
        missing, unexpected = self.load_state_dict(new_state_dict, strict=False)
        
        # Cross-reference with all keys that *should* be trained (ignoring freeze locks)
        trainable_names = {k for k, p in self.named_parameters() if p.requires_grad or 'lora' in k.lower() or 'dora' in k.lower() or 'calibration' in k.lower() or 'mlp_head' in k.lower()}

        missing_trainable = set(missing).intersection(trainable_names)
        if load_wt_only:
            missing_trainable = {k for k in missing_trainable if not any(x in k for x in ['mt_adapter', 'peft_mt', 'calibration_head_mt', 'mlp_head_mt'])}
        if getattr(self, 'disable_calibration', False):
            missing_trainable = {k for k in missing_trainable if 'calibration_head' not in k}
        
        logging.info(f"Checkpoint Keys Found: {len(new_state_dict) + len(unexpected)}")
        logging.info(f"Keys Mapped to Model: {len(new_state_dict)}")
        logging.info(f"Missing Parameters: {len(missing_trainable)}")
        
        if missing_trainable:
            logging.error("\n--- Missing Modules (Not Loaded) ---")
            logging.error("These parameters were not found in the checkpoint and retain their random initialization:")
            
            missing_groups = defaultdict(int)
            for k in missing_trainable:
                if 'wt_adapter' in k or 'peft_wt' in k: missing_groups['WT Adapter'] += 1
                elif 'mt_adapter' in k or 'peft_mt' in k: missing_groups['MT Adapter'] += 1
                elif 'peft_fused' in k or 'default' in k: missing_groups['Fused Adapter'] += 1
                elif 'calibration_head' in k: missing_groups['Calibration Head'] += 1
                else: missing_groups['Other'] += 1
                
            for group, count in missing_groups.items():
                logging.error(f"  > {group:<25}: {count} tensors")
                
            logging.debug("Detailed missing keys:")
            for k in sorted(missing_trainable)[:10]: logging.debug(f"  - {k}")
            if len(missing_trainable) > 10: logging.debug(f"  ... and {len(missing_trainable)-10} more.")
            logging.error("---------------------------------------------")
            if self.strict_loading:
                raise KeyError('Expected parameters were missing from the LoRA, suggesting that the wrong configuration was used.')

        if unexpected:
            logging.error(f"Unexpected Tensors in Checkpoint (Ignored): {len(unexpected)}")
            logging.debug(f"Unexpected checkpoint keys: {unexpected}")

        logging.info("=== Checkpoint Loading Complete ===\n")

    def apply_calibration_overrides(
        self,
        *,
        scale_wt: Optional[float] = None,
        bias_wt: Optional[float] = None,
        scale_mt: Optional[float] = None,
        bias_mt: Optional[float] = None,
    ) -> bool:
        """Apply optional manual per-head affine calibration overrides after checkpoint loading.

        Returns True if any override was applied, False if all arguments were None.
        Raises ValueError if calibration is disabled or if conflicting WT/MT values are supplied in fused mode.
        """
        if scale_wt is None and bias_wt is None and scale_mt is None and bias_mt is None:
            return False
        if getattr(self, 'disable_calibration', False):
            raise ValueError(
                "Manual calibration overrides (--cal_scale_wt/--cal_bias_wt/--cal_scale_mt/--cal_bias_mt) "
                "cannot be combined with --disable_calibration."
            )
        if self.adapter_mode == 'fused':
            cal_f = getattr(self, 'calibration_head_fused', None)
            if cal_f is None:
                raise ValueError("Model has no calibration_head_fused to override.")
            if scale_wt is not None and scale_mt is not None and abs(float(scale_wt) - float(scale_mt)) > 1e-12:
                raise ValueError(
                    f"Fused adapter mode shares one calibration head; got conflicting scale_wt={scale_wt} and scale_mt={scale_mt}."
                )
            if bias_wt is not None and bias_mt is not None and abs(float(bias_wt) - float(bias_mt)) > 1e-12:
                raise ValueError(
                    f"Fused adapter mode shares one calibration head; got conflicting bias_wt={bias_wt} and bias_mt={bias_mt}."
                )
            cal_f.set_parameters(
                scale=scale_wt if scale_wt is not None else scale_mt,
                bias=bias_wt if bias_wt is not None else bias_mt,
            )
            logging.info(
                f"Applied manual calibration override (fused): scale={float(cal_f.scale):.4f}, "
                f"bias={float(cal_f.bias) if cal_f.bias is not None else 0.0:.4f}"
            )
            return True

        cal_wt = getattr(self, 'calibration_head_wt', None)
        cal_mt = getattr(self, 'calibration_head_mt', None)
        if scale_wt is not None or bias_wt is not None:
            if cal_wt is None:
                raise ValueError("Model has no calibration_head_wt to override.")
            cal_wt.set_parameters(scale=scale_wt, bias=bias_wt)
        if scale_mt is not None or bias_mt is not None:
            if cal_mt is None:
                raise ValueError("Model has no calibration_head_mt to override.")
            cal_mt.set_parameters(scale=scale_mt, bias=bias_mt)
        wt_s = float(cal_wt.scale) if cal_wt is not None else float('nan')
        wt_b = float(cal_wt.bias) if (cal_wt is not None and cal_wt.bias is not None) else 0.0
        mt_s = float(cal_mt.scale) if cal_mt is not None else float('nan')
        mt_b = float(cal_mt.bias) if (cal_mt is not None and cal_mt.bias is not None) else 0.0
        logging.info(
            f"Applied manual calibration overrides: WT(scale={wt_s:.4f}, bias={wt_b:.4f}), "
            f"MT(scale={mt_s:.4f}, bias={mt_b:.4f})"
        )
        return True

    def forward_batch(self, batch_in: Dict[str, Any], cached_wt_esm3: Optional[Dict[str, torch.Tensor]] = None, skip_reverse: bool = False, mask_strategy: Union[str, Dict[str, Optional[str]], None] = None) -> Dict[str, torch.Tensor]:
        """Run inference over a collated batch, blending WT and MT adapter predictions.

        Computes the WT-context pass and (unless ``skip_reverse``) the MT-context pass, then
        combines them as ``(1 - lambda) * y_wt + lambda * y_mt`` (``lambda = self.epistasis_weight``)
        and reports ensemble epistasis ``combined_pred - wt_lora_pred``.
        """
        if self.training: raise AssertionError("forward_batch is for inference only. Use forward_partitioned for training.")

        wt_out = self.forward_partitioned(batch_in, pass_type='wt', cached_wt_esm3=cached_wt_esm3, mask_strategy=_per_pass(mask_strategy, 'wt'))
        if not skip_reverse and (not getattr(self, 'freeze_backbone', False) or getattr(self, 'mlp_antisym_diff', False)):
            mt_out = self.forward_partitioned(batch_in, pass_type='mt', mask_strategy=_per_pass(mask_strategy, 'mt'))
        else:
            mt_out = wt_out
        
        wt_pred_cal, mt_pred_cal = wt_out['pred_calibrated'], mt_out['pred_calibrated']
        wt_pred_raw, mt_pred_raw = wt_out['pred_raw'], mt_out['pred_raw']

        if getattr(self, 'mlp_antisym_diff', False):
            # Antisymmetric local potential difference: sum_k (g(h_MT[p_k]) - g(h_WT[p_k]))
            combined_pred = mt_pred_cal + wt_pred_cal
            epi_pred = torch.zeros_like(combined_pred)
        else:
            combined_pred = combine_predictions(wt_pred_cal, mt_pred_cal, epistasis_weight=getattr(self, 'epistasis_weight', 0.5))

            # Epistasis prediction: ensemble combined prediction minus the wild-type additive baseline,
            # i.e. epistasis_weight * (mt_pred_cal - wt_pred_cal) = 0.5 * (MT - WT) at default epistasis_weight=0.5.
            epi_pred = combined_pred - wt_pred_cal

        if skip_reverse:
            mt_pred_raw, mt_pred_cal, combined_pred, epi_pred = float('nan'), float('nan'), float('nan'), float('nan')

        return {'wt_lora_pred': wt_pred_cal, 'mt_lora_pred': mt_pred_cal, 'wt_lora_raw': wt_pred_raw, 'mt_lora_raw': mt_pred_raw, 'combined_pred': combined_pred, 'epi_pred': epi_pred}

    def forward_cycle(self, batch_in: Dict[str, Any], mask_strategy: Union[str, Dict[str, Optional[str]], None] = None,
                      include_mt: bool = True) -> Dict[str, torch.Tensor]:
        """
        The two passes forward_batch does not run, both returned as a FORWARD (wild type -> mutant) ddG estimate:

        * wt_rev: the WT adapter on the MUTATED sequence, asked about the reverse mutation (mutant -> wild type): the adapter's native readout of
          the reverse change, calibrated as usual and negated.
        * mt_fwd: the MT adapter on the WILD-TYPE sequence, scoring the forward mutation (an input regime it never trains on: a probe).

        With forward_batch's WT pass (wt_fwd) and MT pass (mt_rev: mutated sequence in; its readout is the forward one up to sign) they make
        the 2 x 2 of adapters and directions behind the symmetrised heads of the epistasis hierarchy, HEAD_MUT = (X + ~X)/2.

        ``include_mt=False`` returns only ``wt_rev``, for a run whose MT head is not trained (a WT-only sweep): the ctx control is
        the WT adapter read in reverse and does not need the MT probe, which would only be a forward through an untrained adapter.
        """
        if self.training:
            raise AssertionError("forward_cycle is for inference only.")
        rev = dict(batch_in)
        rev['wt_sequence_tokens'] = batch_in['mt_sequence_tokens']
        rev['wt_id'], rev['mt_id'] = batch_in['mt_id'], batch_in['wt_id']
        wt_rev = self.forward_partitioned(rev, pass_type='wt', mask_strategy=_per_pass(mask_strategy, 'wt'))['pred_calibrated']
        if not include_mt:
            return {'wt_rev': -wt_rev}
        fwd = dict(batch_in)
        fwd['mt_sequence_tokens'] = batch_in['wt_sequence_tokens']
        mt_fwd = self.forward_partitioned(fwd, pass_type='mt', mask_strategy=_per_pass(mask_strategy, 'mt'))['pred_calibrated']
        return {'wt_rev': -wt_rev, 'mt_fwd': mt_fwd}

    def _process_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Optionally normalize canonical 20-AA logits via log-softmax when ``self.log_likelihood`` is enabled."""
        if not self.log_likelihood: return logits
        idx = self.canonical_idx_tensor
        log_probs_canonical = torch.nn.functional.log_softmax(logits[:, :, idx], dim=-1)
        full_log_probs = torch.full_like(logits, float('-inf'))
        full_log_probs[:, :, idx] = log_probs_canonical
        return full_log_probs

    def _logits_from_esm3_output(self, out, pass_type: str) -> torch.Tensor:
        """Extract per-position amino-acid scores from ESM3 output (pretrained sequence_head or MLP probe)."""
        if getattr(self, 'mlp_head', False):
            if getattr(self, 'adapter_mode', 'dual') == 'fused':
                head = self.mlp_head_fused
            else:
                head = self.mlp_head_wt if pass_type == 'wt' else self.mlp_head_mt
            emb = out.embeddings if hasattr(out, 'embeddings') else out
            raw = head(emb)
            if getattr(self, 'mlp_raw_output', False):
                return raw.float()
            return self._process_logits(raw.float())
        return self._process_logits(out.sequence_logits.float())

    def _mt_pass_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """The MT pass's input: native_cond rows get the WT pass's sequence only in a --native_cond_for_mt model."""
        return native_cond_mt_batch(batch) if self.native_cond_mt_input else batch

    def forward_site_llr_direct(
        self,
        seqs: torch.Tensor,
        read_pos: torch.Tensor,
        wt_at_read: torch.Tensor,
        pass_type: str,
    ) -> torch.Tensor:
        """Fast exact LLR readout for already-unique ESMC sequences at 1 (``[R]``) or K (``[R, K]``) read positions.

        Avoids ``torch.unique`` GPU-CPU syncs and gathers hidden states at ``read_pos`` before ``transformer.norm``
        and ``sequence_head``.
        """
        if getattr(self, 'adapter_mode', 'dual') == 'dual':
            active_model = self.peft_wt if pass_type == 'wt' else self.peft_mt
        else:
            active_model = self.peft_fused
        squeeze_k = (read_pos.ndim == 1)
        rp = read_pos.unsqueeze(1) if squeeze_k else read_pos      # [R, K]
        wt = wt_at_read.unsqueeze(1) if squeeze_k else wt_at_read  # [R, K]
        out = self._forward_esmc_fast(
            active_model.model,
            seqs,
            grad_checkpointing=bool(getattr(self, '_grad_checkpointing', False)),
            read_positions=rp,
        )
        logits = self._process_logits(out.sequence_logits.float())  # [R, K, V]
        llr = logits[:, :, self.canonical_idx_tensor] - logits.gather(2, wt.unsqueeze(-1))
        return llr.squeeze(1) if squeeze_k else llr

    def forward_site_llr(self, seqs: torch.Tensor, read_pos: torch.Tensor, wt_at_read: torch.Tensor, pass_type: str,
                         coords: Optional[torch.Tensor] = None, struct_tokens: Optional[torch.Tensor] = None,
                         plddt: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The raw LLR of all 20 residues at one position per row, ``[R, 20]``: ``logit[x] - logit[wt]`` at ``read_pos[r]``, in the order of
        ``valid_canonical_aas``. One forward per row reads the whole alphabet, and the wild-type residue itself reads exactly 0. ``seqs`` are
        complete input sequences (the caller has masked the site and applied any partner mutation); every row shares the library's structure.
        This is the pass of block training (``esm_msr.blocks``).
        """
        R = int(seqs.shape[0])
        if getattr(self, 'adapter_mode', 'dual') == 'dual':
            active_model = self.peft_wt if pass_type == 'wt' else self.peft_mt
        else:
            active_model = self.peft_fused
        # Identical rows are one forward: an UNMASKED wild-type pass carries the same sequence for every position it reads, and a pair block's
        # unmasked mutant passes read both sites of one sequence. Rows that are all different (masked sites) take the plain path unchanged.
        uniq, inv = torch.unique(seqs, dim=0, return_inverse=True)
        n = int(uniq.shape[0]) if uniq.shape[0] < R else R
        one = lambda t: None if t is None else t[0:1].expand(n, *([-1] * (t.ndim - 1)))
        if n < R:
            if getattr(self, 'freeze_backbone', False):
                emb = None
                cache_key = None
                if n == 1:
                    if coords is not None and coords.numel() > 0:
                        flat_c = coords.reshape(-1)
                        finite_c = flat_c[torch.isfinite(flat_c)]
                        c_sig = float(finite_c[:16].sum().item()) if finite_c.numel() > 0 else 0.0
                    else:
                        c_sig = 0.0
                    cache_key = (uniq[0].detach().cpu().numpy().tobytes(), round(c_sig, 4))
                    emb = self._frozen_emb_cache.get(cache_key)
                if emb is None:
                    with torch.no_grad():
                        out = self._get_esm3_outputs(uniq, one(coords), one(struct_tokens), one(plddt), active_model=active_model)
                        emb = out.embeddings.detach()
                    if cache_key is not None and len(self._frozen_emb_cache) < 512:
                        self._frozen_emb_cache[cache_key] = emb.to('cpu', dtype=torch.bfloat16)
                else:
                    emb = emb.to(device=seqs.device)
                logits = self._logits_from_esm3_output(emb, pass_type)
            else:
                out = self._get_esm3_outputs(uniq, one(coords), one(struct_tokens), one(plddt), active_model=active_model)
                logits = self._logits_from_esm3_output(out, pass_type)
            row = logits[inv, read_pos]
        else:
            if getattr(self, 'freeze_backbone', False):
                with torch.no_grad():
                    out = self._get_esm3_outputs(seqs, one(coords), one(struct_tokens), one(plddt), active_model=active_model)
                    emb = out.embeddings.detach()
                logits = self._logits_from_esm3_output(emb, pass_type)
            else:
                out = self._get_esm3_outputs(seqs, one(coords), one(struct_tokens), one(plddt), active_model=active_model)
                logits = self._logits_from_esm3_output(out, pass_type)
            row = logits[torch.arange(R, device=seqs.device), read_pos]
        return row[:, self.canonical_idx_tensor] - row.gather(1, wt_at_read.view(-1, 1))

    def forward_partitioned(self, batch: Dict[str, Any], pass_type: str, cached_wt_esm3: Optional[Dict[str, torch.Tensor]] = None, mask_strategy: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Evaluate one adapter pass (``'wt'`` or ``'mt'``) and return raw/calibrated LLR sums.

        Computes per-site log-odds ``logit[mt] - logit[wt]`` summed over mutated sites (``mut_mask``):
        * Unmasked (``mask_strategy=None``): reads logits directly from WT (forward) or MT (reverse)
          sequences, negating the MT reverse LLR ``-(logit[wt] - logit[mt])`` so both share sign.
        * ``'independent'``: masks one mutated site at a time while keeping partner residues visible,
          capturing conditional epistasis in the MT pass.
        * ``'marginal'``: masks all mutated sites simultaneously, yielding strictly additive main effects.
        """
        if pass_type not in ['wt', 'mt']: raise AssertionError(f"pass_type must be 'wt' or 'mt'. Received: {pass_type}")

        if pass_type == 'mt':
            batch = self._mt_pass_batch(batch)
        if getattr(self, 'mask_native_cond_struct', False):
            batch = mask_native_cond_structure_batch(batch)

        seq, mut_pos = batch.get(f'{pass_type}_sequence_tokens'), batch.get('mut_pos')
        wt_id, mt_id, mut_mask = batch.get('wt_id'), batch.get('mt_id'), batch.get('mut_mask')
        coords, struct_tokens, plddt = batch.get('coords'), batch.get('structure_tokens'), batch.get('plddt')

        B, max_muts = seq.shape[0], mut_pos.shape[1]
        safe_pos = mut_pos.clone(); safe_pos[~mut_mask] = 0
        safe_wt_id = wt_id.clone(); safe_wt_id[~mut_mask] = 0
        safe_mt_id = mt_id.clone(); safe_mt_id[~mut_mask] = 0
        b_idx = torch.arange(B, device=seq.device).unsqueeze(1).expand(-1, max_muts)

        pdb_list = batch.get('pdb')
        if B <= 1:
            same_struct = True
        elif isinstance(pdb_list, (list, tuple)) and len(pdb_list) == B:
            same_struct = (len(set(pdb_list)) == 1)
        else:
            same_struct = ((coords is None or bool(torch.equal(coords[0], coords[-1]))) and
                           (struct_tokens is None or bool(torch.equal(struct_tokens[0], struct_tokens[-1]))))

        if mask_strategy is not None:
            if mask_strategy == 'chain':
                mask_strategy = 'independent'  # legacy alias for old hparams.yaml
            if mask_strategy not in ['independent', 'marginal']:
                raise AssertionError(f"Invalid mask_strategy: '{mask_strategy}'. Expected None, 'independent', 'chain', or 'marginal'.")
            if cached_wt_esm3 is not None:
                raise NotImplementedError(f"cached_wt_esm3 cannot be used with mask_strategy='{mask_strategy}'. Each masking pass fundamentally alters the model sequence state.")
            
            mask_token_id = C.SEQUENCE_MASK_TOKEN
            
            if getattr(self, 'adapter_mode', 'dual') == 'dual':
                active_model = self.peft_wt if pass_type == 'wt' else self.peft_mt
            else:
                active_model = self.peft_fused
                
            unsummed_llr = torch.zeros((B, max_muts), dtype=torch.float32, device=seq.device)
            lib_cache = getattr(self, '_masked_logit_cache', None)

            def _expand_b(t: Optional[torch.Tensor], n: int) -> Optional[torch.Tensor]:
                return t[0:1].expand(n, *([-1] * (t.ndim - 1))) if t is not None else None

            def _eval_masked_seqs(seqs_in: torch.Tensor, row_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
                n_rows = seqs_in.shape[0]
                if same_struct:
                    c_in = _expand_b(coords, n_rows)
                    s_in = _expand_b(struct_tokens, n_rows)
                    p_in = _expand_b(plddt, n_rows)
                else:
                    c_in = coords[row_idx] if (coords is not None and row_idx is not None) else coords
                    s_in = struct_tokens[row_idx] if (struct_tokens is not None and row_idx is not None) else struct_tokens
                    p_in = plddt[row_idx] if (plddt is not None and row_idx is not None) else plddt

                has_pdb_id = isinstance(pdb_list, (list, tuple)) and len(pdb_list) == B and len(set(pdb_list)) == 1
                if same_struct and has_pdb_id and lib_cache is not None and not torch.is_grad_enabled():
                    pdb_id = pdb_list[0]
                    seqs_np = seqs_in.detach().cpu().numpy()
                    keys = [(pdb_id, pass_type, seqs_np[r].tobytes()) for r in range(n_rows)]
                    miss_indices = [r for r, k in enumerate(keys) if k not in lib_cache]
                    if miss_indices:
                        miss_t = torch.tensor(miss_indices, dtype=torch.long, device=seqs_in.device)
                        miss_seqs = seqs_in[miss_t]
                        chunk_sz = max(1, B)
                        for st in range(0, len(miss_indices), chunk_sz):
                            en = min(st + chunk_sz, len(miss_indices))
                            sub_n = en - st
                            mc = _expand_b(coords, sub_n)
                            ms = _expand_b(struct_tokens, sub_n)
                            mp = _expand_b(plddt, sub_n)
                            out_m = self._get_esm3_outputs(miss_seqs[st:en], mc, ms, mp, active_model=active_model)
                            logits_m = self._logits_from_esm3_output(out_m, pass_type)
                            for j_local in range(sub_n):
                                r_orig = miss_indices[st + j_local]
                                lib_cache[keys[r_orig]] = logits_m[j_local]
                    return torch.stack([lib_cache[k] for k in keys], dim=0)

                out = self._get_esm3_outputs(seqs_in, c_in, s_in, p_in, active_model=active_model)
                return self._logits_from_esm3_output(out, pass_type)
            
            if mask_strategy == 'independent':
                b_list, i_list, pos_list, seq_list = [], [], [], []
                for i in range(max_muts):
                    curr_mask = mut_mask[:, i]
                    if not curr_mask.any():
                        continue
                    b_valid = torch.where(curr_mask)[0]
                    p_valid = safe_pos[b_valid, i]
                    m_seq = seq[b_valid].clone()
                    m_seq[torch.arange(b_valid.shape[0], device=seq.device), p_valid] = mask_token_id
                    b_list.append(b_valid)
                    i_list.append(torch.full_like(b_valid, i))
                    pos_list.append(p_valid)
                    seq_list.append(m_seq)

                if b_list:
                    b_all = torch.cat(b_list, dim=0)
                    i_all = torch.cat(i_list, dim=0)
                    pos_all = torch.cat(pos_list, dim=0)
                    seqs_all = torch.cat(seq_list, dim=0)

                    if same_struct:
                        unique_seqs, inv_idx = torch.unique(seqs_all, dim=0, return_inverse=True)
                        step_logits_U = _eval_masked_seqs(unique_seqs)
                        mt_logits = step_logits_U[inv_idx, pos_all, safe_mt_id[b_all, i_all]]
                        wt_logits = step_logits_U[inv_idx, pos_all, safe_wt_id[b_all, i_all]]
                        unsummed_llr[b_all, i_all] = mt_logits - wt_logits
                    else:
                        step_logits_M = _eval_masked_seqs(seqs_all, row_idx=b_all)
                        m_idx = torch.arange(seqs_all.shape[0], device=seq.device)
                        mt_logits = step_logits_M[m_idx, pos_all, safe_mt_id[b_all, i_all]]
                        wt_logits = step_logits_M[m_idx, pos_all, safe_wt_id[b_all, i_all]]
                        unsummed_llr[b_all, i_all] = mt_logits - wt_logits

            elif mask_strategy == 'marginal':
                masked_seq = seq.clone()
                
                # Apply all masks simultaneously
                for i in range(max_muts):
                    curr_mask = mut_mask[:, i]
                    batch_idx_valid = torch.where(curr_mask)[0]
                    pos_valid = safe_pos[curr_mask, i]
                    masked_seq[batch_idx_valid, pos_valid] = mask_token_id
                
                if same_struct:
                    unique_seqs, inv_idx = torch.unique(masked_seq, dim=0, return_inverse=True)
                    step_logits_U = _eval_masked_seqs(unique_seqs)
                    step_logits_B = step_logits_U[inv_idx]
                else:
                    step_logits_B = _eval_masked_seqs(masked_seq)
                
                mt_logits, wt_logits = step_logits_B[b_idx, safe_pos, safe_mt_id], step_logits_B[b_idx, safe_pos, safe_wt_id]
                unsummed_llr = torch.where(mut_mask, mt_logits - wt_logits, torch.zeros_like(mt_logits))

        else:
            if pass_type == 'wt' and cached_wt_esm3 is not None:
                ref_seq = cached_wt_esm3['seq']
                # Fast path: when the cached 'seq' is the same storage (e.g. an
                # expand view of the chunk sequence), skip the torch.equal
                # device sync; otherwise fall back to the value check.
                if seq.shape != ref_seq.shape or (
                        seq.data_ptr() != ref_seq.data_ptr()
                        and not torch.equal(seq[0], ref_seq[0])):
                    logging.info(seq[0])
                    logging.info(ref_seq[0])
                    raise AssertionError("Sequence mismatch in cache.")
                logits_B = cached_wt_esm3['logits'].expand(B, -1, -1)
            else:
                if getattr(self, 'adapter_mode', 'dual') == 'dual':
                    active_model = self.peft_wt if pass_type == 'wt' else self.peft_mt
                else:
                    active_model = self.peft_fused

                if pass_type == 'wt' and B >= 1 and same_struct and not getattr(active_model, 'training', False) and bool((seq == seq[0:1]).all()):
                    lib_cache = getattr(self, '_masked_logit_cache', None)
                    has_pdb_id = isinstance(pdb_list, (list, tuple)) and len(pdb_list) == B and len(set(pdb_list)) == 1
                    cache_key = (pdb_list[0], 'wt_unmasked', seq[0].detach().cpu().numpy().tobytes()) if (has_pdb_id and lib_cache is not None and not torch.is_grad_enabled()) else None
                    if cache_key is not None and cache_key in lib_cache:
                        logits_1 = lib_cache[cache_key]
                    else:
                        c_1 = coords[0:1] if coords is not None else None
                        s_1 = struct_tokens[0:1] if struct_tokens is not None else None
                        p_1 = plddt[0:1] if plddt is not None else None
                        out = self._get_esm3_outputs(seq[0:1], c_1, s_1, p_1, active_model=active_model)
                        logits_1 = self._logits_from_esm3_output(out, pass_type)
                        if cache_key is not None:
                            lib_cache[cache_key] = logits_1
                    logits_B = logits_1.expand(B, -1, -1)
                else:
                    out = self._get_esm3_outputs(seq, coords, struct_tokens, plddt, active_model=active_model)
                    logits_B = self._logits_from_esm3_output(out, pass_type)

            if getattr(self, 'mlp_antisym_diff', False):
                g_pos = logits_B[b_idx, safe_pos, 0]
                sign = -1.0 if pass_type == 'wt' else 1.0
                unsummed_llr = torch.where(mut_mask, sign * g_pos, torch.zeros_like(g_pos))
            elif pass_type == 'wt':
                mt_logits, wt_logits = logits_B[b_idx, safe_pos, safe_mt_id], logits_B[b_idx, safe_pos, safe_wt_id]
                unsummed_llr = torch.where(mut_mask, mt_logits - wt_logits, torch.zeros_like(mt_logits))
            elif pass_type == 'mt':
                wt_logits, mt_logits = logits_B[b_idx, safe_pos, safe_wt_id], logits_B[b_idx, safe_pos, safe_mt_id]
                unsummed_llr = -torch.where(mut_mask, wt_logits - mt_logits, torch.zeros_like(wt_logits))

        # --- Shared Post-Processing & Calibration ---
        llr_sum_raw = unsummed_llr.sum(dim=1)
        # Both the sum above and a per-mutation bias are per-position quantities, so the count comes from the
        # same mask that selected the positions.
        n_mut = mut_mask.sum(dim=1)

        if getattr(self, 'disable_calibration', False):
            llr_sum_cal = llr_sum_raw
        elif pass_type == 'wt':
            cal_wt = getattr(self, 'calibration_head_fused', None) if self.adapter_mode == 'fused' else getattr(self, 'calibration_head_wt', None)
            llr_sum_cal = cal_wt(llr_sum_raw, n_mut) if cal_wt is not None else llr_sum_raw
        elif pass_type == 'mt':
            cal_mt = getattr(self, 'calibration_head_fused', None) if self.adapter_mode == 'fused' else getattr(self, 'calibration_head_mt', None)
            if cal_mt is None:
                llr_sum_cal = llr_sum_raw
            elif self.adapter_mode == 'fused' and getattr(self, 'fused_antisymmetric', False):
                llr_sum_cal = -cal_mt(-llr_sum_raw, n_mut)
            else:
                llr_sum_cal = cal_mt(llr_sum_raw, n_mut)

        output_dict = {'pred_calibrated': llr_sum_cal, 'pred_raw': llr_sum_raw, 'unsummed_llr': unsummed_llr}
        return output_dict

    @torch.no_grad()
    def score_screening_batch(self, wt_sequence_tokens: torch.Tensor, mut_pos: torch.Tensor, wt_id: torch.Tensor, mt_id: torch.Tensor, mut_mask: torch.Tensor, coords: Optional[torch.Tensor] = None, structure_tokens: Optional[torch.Tensor] = None, plddt: Optional[torch.Tensor] = None, mask_strategy: Union[str, Dict[str, Optional[str]], None] = None, batch_size: int = 32, skip_reverse: bool = False, cached_wt_esm3: Optional[Dict] = None, quiet: bool = False, auto_batch: Optional["AutoBatchSizer"] = None, is_native_cond: bool = False) -> Dict[str, torch.Tensor]:
        """
        A unified, sparse-input scoring engine. 
        Routes dynamically between dense chunking (for unmasked) and state deduplication (for masked)
        to prevent VRAM explosions while maintaining maximum throughput.
        """
        if self.training:
            raise AssertionError("score_screening_batch is strictly for inference.")
        if wt_sequence_tokens.shape[0] != 1:
            raise AssertionError(f"Memory Guard: score_screening_batch requires exactly ONE wild-type sequence of shape [1, L]. Received shape {wt_sequence_tokens.shape}. Sparse indices must be used to define the batch.")

        B, max_muts = mut_pos.shape
        device = wt_sequence_tokens.device
        _hb = (auto_batch.log if (auto_batch is not None and getattr(auto_batch, 'log', None)) else (lambda m: print(m, flush=True)))
        
        wt_lora_pred = torch.zeros(B, dtype=torch.float32, device=device)
        mt_lora_pred = torch.zeros(B, dtype=torch.float32, device=device)
        combined_pred = torch.zeros(B, dtype=torch.float32, device=device)

        mask_wt = _per_pass(mask_strategy, 'wt')
        mask_mt = _per_pass(mask_strategy, 'mt')
        if mask_wt == 'chain': mask_wt = 'independent'
        if mask_mt == 'chain': mask_mt = 'independent'
        for m_s in (mask_wt, mask_mt):
            if m_s not in (None, 'independent', 'marginal'):
                raise AssertionError(f"Invalid mask_strategy: '{m_s}'. Expected 'independent', 'chain', 'marginal', or None.")

        if mask_wt is None and (mask_mt is None or skip_reverse):
            # ROUTE 1: Dense Chunking for Unmasked (Maximum GPU Saturation, No Hashing Overhead)
            def _dense_chunk(start_idx, end_idx):
                curr_B = end_idx - start_idx

                if (skip_reverse or (getattr(self, 'freeze_backbone', False) and not getattr(self, 'mlp_antisym_diff', False))) and cached_wt_esm3 is not None:
                    # WT-only cached path: the WT pass is served entirely from
                    # the cached logits, so neither dense sequence tensor is
                    # ever read. Skip the O(B) clones and the per-row
                    # torch.where/setitem reconstruction of chunk_mt_seq.
                    chunk_wt_seq = wt_sequence_tokens.expand(curr_B, -1)
                    chunk_mt_seq = chunk_wt_seq
                else:
                    chunk_wt_seq = wt_sequence_tokens.expand(curr_B, -1).clone()
                    chunk_mt_seq = chunk_wt_seq.clone()

                    # Reconstruct dense mutant sequences just-in-time
                    for i in range(curr_B):
                        b = start_idx + i
                        valid_idx = torch.where(mut_mask[b])[0]
                        chunk_mt_seq[i, mut_pos[b, valid_idx]] = mt_id[b, valid_idx]

                chunk_batch = {
                    'wt_sequence_tokens': chunk_wt_seq,
                    'mt_sequence_tokens': chunk_mt_seq,
                    'mut_pos': mut_pos[start_idx:end_idx],
                    'wt_id': wt_id[start_idx:end_idx],
                    'mt_id': mt_id[start_idx:end_idx],
                    'mut_mask': mut_mask[start_idx:end_idx],
                    'coords': coords.expand(curr_B, -1, -1, -1) if coords is not None else None,
                    'structure_tokens': structure_tokens.expand(curr_B, -1) if structure_tokens is not None else None,
                    'plddt': plddt.expand(curr_B, -1) if plddt is not None else None,
                    **({'subset_type': ['native_cond'] * curr_B} if is_native_cond else {}),
                }

                chunk_cache = None
                if cached_wt_esm3 is not None:
                     chunk_cache = {
                         'seq': chunk_wt_seq,
                         'logits': cached_wt_esm3['logits'].expand(curr_B, -1, -1),
                         'embeddings': cached_wt_esm3['embeddings'].expand(curr_B, -1, -1) if cached_wt_esm3.get('embeddings') is not None else None
                     }

                out = self.forward_batch(chunk_batch, cached_wt_esm3=chunk_cache, skip_reverse=skip_reverse, mask_strategy=None)

                wt_lora_pred[start_idx:end_idx] = out['wt_lora_pred']
                mt_lora_pred[start_idx:end_idx] = out['mt_lora_pred']
                combined_pred[start_idx:end_idx] = out['combined_pred']

            if auto_batch is None:
                for start_idx in tqdm(range(0, B, batch_size), desc='Computing dense unmasked mutants', disable=quiet):
                    _dense_chunk(start_idx, min(start_idx + batch_size, B))
            else:
                auto_batch.run(B, _dense_chunk, label=f'dense-B{B}-L{wt_sequence_tokens.shape[1]}')

        else:
            # ROUTE 2: State Deduplication for Masked (Supports symmetric or per-pass asymmetric masking)
            if mask_wt is not None and cached_wt_esm3 is not None:
                raise NotImplementedError(f"cached_wt_esm3 cannot be used when WT mask_strategy='{mask_wt}'.")

            mask_token_id = int(C.SEQUENCE_MASK_TOKEN)
            wt_state_reqs = defaultdict(set)
            mt_state_reqs = defaultdict(set)
            state_map = defaultdict(dict)

            base_wt = wt_sequence_tokens.squeeze(0)
            mut_pos_cpu = mut_pos.detach().cpu().tolist()
            mt_id_cpu = mt_id.detach().cpu().tolist()
            mut_mask_cpu = mut_mask.detach().cpu().tolist()

            _tA = time.time()
            _hb(f"    [PHASE-A] start B={B} L={wt_sequence_tokens.shape[1]} (wt={mask_wt}, mt={mask_mt})")
            for b in tqdm(range(B), desc='Constructing efficient masked batches to evaluate', disable=quiet):
                if b and b % 100_000 == 0:
                    _hb(f"    [PHASE-A] {b}/{B} ({time.time()-_tA:.0f}s)")
                valid_indices = [i for i, m in enumerate(mut_mask_cpu[b]) if m]
                if not valid_indices:
                    continue

                if mask_wt == 'independent':
                    wt_keys = {i: ((mut_pos_cpu[b][i], mask_token_id),) for i in valid_indices}
                elif mask_wt == 'marginal':
                    wk = tuple(sorted((mut_pos_cpu[b][i], mask_token_id) for i in valid_indices))
                    wt_keys = {i: wk for i in valid_indices}
                else:
                    wt_keys = {i: None for i in valid_indices}

                if not skip_reverse and mask_mt == 'independent':
                    mt_keys = {}
                    for i in valid_indices:
                        ov = {}
                        for j in valid_indices:
                            ov[mut_pos_cpu[b][j]] = int(mt_id_cpu[b][j])
                        ov[mut_pos_cpu[b][i]] = mask_token_id
                        mt_keys[i] = tuple(sorted(ov.items()))
                elif not skip_reverse and mask_mt == 'marginal':
                    mk = tuple(sorted((mut_pos_cpu[b][i], mask_token_id) for i in valid_indices))
                    mt_keys = {i: mk for i in valid_indices}
                else:
                    mt_keys = {i: None for i in valid_indices}

                for i in valid_indices:
                    pos = mut_pos_cpu[b][i]
                    wk, mk = wt_keys[i], mt_keys[i]
                    if wk is not None:
                        wt_state_reqs[wk].add(pos)
                    if mk is not None:
                        mt_state_reqs[mk].add(pos)
                    state_map[b][i] = (wk, mk)

            _hb(f"    [PHASE-A] done in {time.time()-_tA:.0f}s: {len(wt_state_reqs)} unique wt states, {len(mt_state_reqs)} unique mt states")

            def compute_cache(states_reqs, active_model, label, pass_type):
                cache = defaultdict(dict)
                if not states_reqs:
                    return cache
                states_list = list(states_reqs.keys())
                done, t0, next_hb = 0, time.time(), 100_000

                def _state_chunk(start_idx, end_idx):
                    nonlocal done, next_hb
                    batch_keys = states_list[start_idx:end_idx]
                    curr_b = len(batch_keys)
                    batch_tensor = base_wt.unsqueeze(0).expand(curr_b, -1).clone()
                    for j, state_key in enumerate(batch_keys):
                        for p_ov, tok_ov in state_key:
                            batch_tensor[j, p_ov] = tok_ov

                    b_coords = coords.expand(curr_b, -1, -1, -1) if coords is not None else None
                    b_struct = structure_tokens.expand(curr_b, -1) if structure_tokens is not None else None
                    b_plddt = plddt.expand(curr_b, -1) if plddt is not None else None

                    out = self._get_esm3_outputs(batch_tensor, b_coords, b_struct, b_plddt, active_model=active_model)
                    logits = self._logits_from_esm3_output(out, pass_type)

                    for j, state_key in enumerate(batch_keys):
                        for p in states_reqs[state_key]:
                            cache[state_key][p] = logits[j, p, :].clone()
                    done += curr_b
                    if done >= next_hb:
                        _hb(f"    [CACHE {label}] {done}/{len(states_list)} states ({time.time()-t0:.0f}s)")
                        next_hb += 100_000

                if auto_batch is None:
                    for start_idx in tqdm(range(0, len(states_list), batch_size), desc='Computing cache', disable=quiet):
                        _state_chunk(start_idx, min(start_idx + batch_size, len(states_list)))
                else:
                    auto_batch.run(len(states_list), _state_chunk, label=label)
                return cache

            is_dual = getattr(self, 'adapter_mode', 'dual') == 'dual'
            _L = wt_sequence_tokens.shape[1]
            active_wt = self.peft_wt if is_dual else self.peft_fused
            active_mt = self.peft_mt if is_dual else self.peft_fused

            unsummed_llr_wt = torch.zeros((B, max_muts), dtype=torch.float32, device=device)
            unsummed_llr_mt = torch.zeros((B, max_muts), dtype=torch.float32, device=device)

            safe_pos = mut_pos.clone(); safe_pos[~mut_mask] = 0
            safe_wt = wt_id.clone(); safe_wt[~mut_mask] = 0
            safe_mt = mt_id.clone(); safe_mt[~mut_mask] = 0

            if mask_wt is None:
                if cached_wt_esm3 is not None:
                    wt_logits_1L = cached_wt_esm3['logits']
                else:
                    out_wt = self._get_esm3_outputs(wt_sequence_tokens, coords, structure_tokens, plddt, active_model=active_wt)
                    wt_logits_1L = self._logits_from_esm3_output(out_wt, 'wt')
                wt_pass_mt = wt_logits_1L[0, safe_pos, safe_mt]
                wt_pass_wt = wt_logits_1L[0, safe_pos, safe_wt]
                unsummed_llr_wt = torch.where(mut_mask, wt_pass_mt - wt_pass_wt, torch.zeros_like(wt_pass_mt))
                wt_cache = {}
            else:
                wt_cache = compute_cache(wt_state_reqs, active_wt, label=f'wt-L{_L}', pass_type='wt')

            if not skip_reverse and getattr(self, 'freeze_backbone', False):
                unsummed_llr_mt = unsummed_llr_wt.clone()
                mt_cache = {}
            elif not skip_reverse:
                if mask_mt is None:
                    use_wt_for_mt = bool(is_native_cond and getattr(self, 'native_cond_mt_input', False))
                    def _dense_mt_chunk(start_idx, end_idx):
                        curr_B = end_idx - start_idx
                        if use_wt_for_mt:
                            chunk_mt_seq = wt_sequence_tokens.expand(curr_B, -1)
                        else:
                            chunk_mt_seq = wt_sequence_tokens.expand(curr_B, -1).clone()
                            for i_loc in range(curr_B):
                                b_abs = start_idx + i_loc
                                v_idx = torch.where(mut_mask[b_abs])[0]
                                chunk_mt_seq[i_loc, mut_pos[b_abs, v_idx]] = mt_id[b_abs, v_idx]
                        chunk_batch = {
                            'wt_sequence_tokens': wt_sequence_tokens.expand(curr_B, -1),
                            'mt_sequence_tokens': chunk_mt_seq,
                            'mut_pos': mut_pos[start_idx:end_idx],
                            'wt_id': wt_id[start_idx:end_idx],
                            'mt_id': mt_id[start_idx:end_idx],
                            'mut_mask': mut_mask[start_idx:end_idx],
                            'coords': coords.expand(curr_B, -1, -1, -1) if coords is not None else None,
                            'structure_tokens': structure_tokens.expand(curr_B, -1) if structure_tokens is not None else None,
                            'plddt': plddt.expand(curr_B, -1) if plddt is not None else None,
                        }
                        mt_out = self.forward_partitioned(chunk_batch, pass_type='mt', mask_strategy=None)
                        unsummed_llr_mt[start_idx:end_idx] = mt_out['unsummed_llr']

                    if auto_batch is None:
                        for start_idx in tqdm(range(0, B, batch_size), desc='Computing dense MT mutants', disable=quiet):
                            _dense_mt_chunk(start_idx, min(start_idx + batch_size, B))
                    else:
                        auto_batch.run(B, _dense_mt_chunk, label=f'dense-mt-B{B}-L{_L}')
                    mt_cache = {}
                elif is_dual or mask_wt is None:
                    mt_cache = compute_cache(mt_state_reqs, active_mt, label=f'mt-L{_L}', pass_type='mt')
                else:
                    missing_mt = {
                        tup: poses for tup, poses in mt_state_reqs.items()
                        if tup not in wt_cache or not poses.issubset(wt_cache[tup].keys())
                    }
                    mt_cache = wt_cache
                    if missing_mt:
                        extra_cache = compute_cache(missing_mt, self.peft_fused, label=f'fused-mt-L{_L}', pass_type='mt')
                        for tup, pmap in extra_cache.items():
                            mt_cache.setdefault(tup, {}).update(pmap)
            else:
                mt_cache = {}

            _tC = time.time()
            _hb(f"    [COLLATE] start B={B}")
            wt_id_cpu = wt_id.detach().cpu().tolist()
            if mask_wt is not None or (not skip_reverse and mask_mt is not None):
                for b in tqdm(range(B), desc='Collating results', disable=quiet):
                    if b and b % 100_000 == 0:
                        _hb(f"    [COLLATE] {b}/{B} ({time.time()-_tC:.0f}s)")
                    valid_indices = [i for i, m in enumerate(mut_mask_cpu[b]) if m]
                    for i in valid_indices:
                        wt_tup, mt_tup = state_map[b][i]
                        pos = mut_pos_cpu[b][i]
                        w_id, m_id = wt_id_cpu[b][i], mt_id_cpu[b][i]

                        if wt_tup is not None:
                            wt_pass_mt_logit = wt_cache[wt_tup][pos][m_id]
                            wt_pass_wt_logit = wt_cache[wt_tup][pos][w_id]
                            unsummed_llr_wt[b, i] = wt_pass_mt_logit - wt_pass_wt_logit

                        if not skip_reverse and mt_tup is not None:
                            mt_pass_wt_logit = mt_cache[mt_tup][pos][w_id]
                            mt_pass_mt_logit = mt_cache[mt_tup][pos][m_id]
                            unsummed_llr_mt[b, i] = mt_pass_mt_logit - mt_pass_wt_logit
            if skip_reverse:
                unsummed_llr_mt = unsummed_llr_wt.clone()

            _hb(f"    [COLLATE] done in {time.time()-_tC:.0f}s")

            wt_llr_sum = unsummed_llr_wt.sum(dim=1)
            mt_llr_sum = unsummed_llr_mt.sum(dim=1)

            _n_mut = mut_mask.sum(dim=1)
            if getattr(self, 'disable_calibration', False):
                wt_lora_pred = wt_llr_sum
                mt_lora_pred = mt_llr_sum
            elif self.adapter_mode == 'fused':
                cal_f = getattr(self, 'calibration_head_fused', None)
                wt_lora_pred = cal_f(wt_llr_sum, _n_mut) if cal_f is not None else wt_llr_sum
                if cal_f is None:
                    mt_lora_pred = mt_llr_sum
                elif getattr(self, 'fused_antisymmetric', False):
                    mt_lora_pred = -cal_f(-mt_llr_sum, _n_mut)
                else:
                    mt_lora_pred = cal_f(mt_llr_sum, _n_mut)
            else:
                cal_wt = getattr(self, 'calibration_head_wt', None)
                cal_mt = getattr(self, 'calibration_head_mt', None)
                wt_lora_pred = cal_wt(wt_llr_sum, _n_mut) if cal_wt is not None else wt_llr_sum
                mt_lora_pred = cal_mt(mt_llr_sum, _n_mut) if cal_mt is not None else mt_llr_sum

            if skip_reverse:
                mt_lora_pred = torch.full_like(wt_lora_pred, float('nan'))
                combined_pred = torch.full_like(wt_lora_pred, float('nan'))
            else:
                combined_pred = combine_predictions(wt_lora_pred, mt_lora_pred, epistasis_weight=getattr(self, 'epistasis_weight', 0.5))

        return {'wt_lora_pred': wt_lora_pred, 'mt_lora_pred': mt_lora_pred, 'combined_pred': combined_pred}