"""HuggingFace base-model and LoRA checkpoint download & cache utilities for ESM-MSR.

Usable both as an importable library (including automatic ``hf://...`` checkpoint resolution
in :mod:`esm_msr.inference`) and as a standalone CLI invoked directly or from the ChimeraX GUI::

    python -m esm_msr.downloads status
    python -m esm_msr.downloads base --backbone esmc_600m
    python -m esm_msr.downloads base --backbone esmc_6b
    python -m esm_msr.downloads lora --repo_id sareeves96/esm-msr --local_dir LoRA_models/esm-msr
    python -m esm_msr.downloads list-loras --repo_id sareeves96/esm-msr
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

from esm_msr.config import DEFAULT_BACKBONE, resolve_backbone

DEFAULT_HF_LORA_REPO = "sareeves96/esm-msr"
DOWNLOAD_DONE_PREFIX = "[DOWNLOAD_DONE] "

BASE_MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "esm3_sm_open_v0": {
        "display_name": "ESM3-small-open (1.4B, structure + seq)",
        "short_name": "ESM3-small-open",
        "repo_id": "biohub/esm3-sm-open-v1",
        "alt_repo_ids": ("EvolutionaryScale/esm3-sm-open-v1",),
        "required_relpaths": (
            "data/weights/esm3_sm_open_v1.pth",
            "data/weights/esm3_structure_encoder_v0.pth",
        ),
        "approx_size": "~2.8 GB",
        "sequence_only": False,
    },
    "esmc_600m": {
        "display_name": "ESMC-600M (600M, seq-only)",
        "short_name": "ESMC-600M",
        "repo_id": "biohub/esmc-600m-2024-12",
        "alt_repo_ids": ("EvolutionaryScale/esmc-600m-2024-12",),
        "required_relpaths": ("data/weights/esmc_600m_2024_12_v0.pth",),
        "approx_size": "~1.2 GB",
        "sequence_only": True,
    },
    "esmc_6b": {
        "display_name": "ESMC-6B (6B, seq-only)",
        "short_name": "ESMC-6B",
        "repo_id": "biohub/esmc-6b-2024-12",
        "alt_repo_ids": (),
        "required_relpaths": ("model.safetensors.index.json",),
        "approx_size": "~24 GB disk / ~12 GB bf16",
        "sequence_only": True,
    },
    "esmc_300m": {
        "display_name": "ESMC-300M (300M, seq-only)",
        "short_name": "ESMC-300M",
        "repo_id": "biohub/esmc-300m-2024-12",
        "alt_repo_ids": ("EvolutionaryScale/esmc-300m-2024-12",),
        "required_relpaths": ("data/weights/esmc_300m_2024_12_v0.pth",),
        "approx_size": "~0.6 GB",
        "sequence_only": True,
    },
}

_CKPT_EXTS = (".safetensors", ".ckpt")
_SEED_SORT_RE = re.compile(r"(\d+)")


def _natural_sort_key(text: str) -> tuple:
    parts = _SEED_SORT_RE.split(text.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _hf_hub_cache_roots() -> List[Path]:
    roots: List[Path] = []
    seen: set[str] = set()
    for env_key, suffix in (("HF_HUB_CACHE", ""), ("HF_HOME", "hub")):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val) / suffix if suffix else Path(val)
            key = str(p)
            if key not in seen:
                roots.append(p)
                seen.add(key)
    default_root = Path.home() / ".cache" / "huggingface" / "hub"
    if str(default_root) not in seen:
        roots.append(default_root)
    return roots


def is_complete_esmc_6b_dir(directory: Path) -> bool:
    """Return True if ``directory`` contains a complete ESMC-6B snapshot (remapped or sharded)."""
    if not directory.is_dir():
        return False
    if (directory / "esmc_6b_bf16_remapped.safetensors").is_file():
        return True
    idx_p = directory / "model.safetensors.index.json"
    if not idx_p.is_file():
        return False
    try:
        shards = set(json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {}).values())
    except Exception:
        return False
    return bool(shards) and all((directory / shard).is_file() for shard in shards)


def is_complete_base_model_dir(backbone: str, directory: Path) -> bool:
    """Return True if ``directory`` holds the required weight files for ``backbone``."""
    bb = resolve_backbone(backbone)
    if not directory.is_dir():
        return False
    if bb == "esmc_6b":
        return is_complete_esmc_6b_dir(directory)
    spec = BASE_MODEL_REGISTRY[bb]
    return all((directory / rel).is_file() for rel in spec["required_relpaths"])


def _candidate_roots_from_override(override_path: str) -> List[Path]:
    p = Path(override_path).expanduser()
    if not p.exists():
        return []
    base = p.parent if p.is_file() else p
    cands = [base]
    for parent in list(base.parents)[:3]:
        cands.append(parent)
    return cands


def find_cached_base_model(backbone: str, local_override: Optional[str] = None) -> Optional[Path]:
    """Locate a complete local or HuggingFace-cached snapshot for ``backbone``, or return ``None``."""
    bb = resolve_backbone(backbone)
    spec = BASE_MODEL_REGISTRY[bb]

    if local_override:
        for cand in _candidate_roots_from_override(local_override):
            if is_complete_base_model_dir(bb, cand):
                return cand.resolve()

    if bb == "esmc_6b":
        env_dir = os.environ.get("ESMC6B_DIR", "").strip()
        if env_dir:
            p_env = Path(env_dir).expanduser()
            if is_complete_esmc_6b_dir(p_env):
                return p_env.resolve()
        direct = Path.home() / ".cache" / "huggingface" / "esmc-6b-2024-12"
        if is_complete_esmc_6b_dir(direct):
            return direct.resolve()

    repo_ids = (spec["repo_id"],) + tuple(spec.get("alt_repo_ids", ()))
    for hub_root in _hf_hub_cache_roots():
        for repo_id in repo_ids:
            snaps = hub_root / f"models--{repo_id.replace('/', '--')}" / "snapshots"
            if not snaps.is_dir():
                continue
            try:
                children = sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            except OSError:
                continue
            for cand in children:
                if is_complete_base_model_dir(bb, cand):
                    return cand.resolve()

    return None


def download_base_model(
    backbone: str = DEFAULT_BACKBONE,
    *,
    local_dir: Optional[str] = None,
    token: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Download base model weights from HuggingFace Hub into the standard HF cache (or ``local_dir``)."""
    from huggingface_hub import snapshot_download

    bb = resolve_backbone(backbone)
    spec = BASE_MODEL_REGISTRY[bb]
    repo_id = spec["repo_id"]
    resolved_token = (token or os.environ.get("HF_TOKEN") or "").strip() or None

    if not force:
        existing = find_cached_base_model(bb, local_override=local_dir)
        if existing is not None and (not local_dir or Path(local_dir).expanduser().resolve() in (existing, *existing.parents)):
            logging.info(f"[{bb}] Base model already cached at: {existing}")
            return existing

    logging.info(f"[{bb}] Downloading {spec['short_name']} ({spec['approx_size']}) from HuggingFace repo '{repo_id}'...")
    dl_kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "token": resolved_token,
        "force_download": bool(force),
    }
    if local_dir:
        dest = Path(local_dir).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        dl_kwargs["local_dir"] = str(dest)

    snap_path = Path(snapshot_download(**dl_kwargs)).resolve()
    if not is_complete_base_model_dir(bb, snap_path):
        raise RuntimeError(
            f"Download finished at '{snap_path}', but expected weight files for {bb!r} were not found."
        )
    logging.info(f"[{bb}] Ready at: {snap_path}")
    return snap_path


def group_repo_lora_files(file_list: Sequence[str], repo_id: str = DEFAULT_HF_LORA_REPO) -> List[Dict[str, Any]]:
    """Group checkpoint files (``.safetensors`` / ``.ckpt``) and sibling ``hparams.yaml`` by subfolder."""
    by_folder: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"seeds": [], "has_hparams": False, "has_readme": False})

    for raw in file_list:
        rel = str(raw).strip().lstrip("/")
        if not rel:
            continue
        parts = rel.rsplit("/", 1)
        folder, fname = (parts[0], parts[1]) if len(parts) == 2 else ("", parts[0])
        lower = fname.lower()
        if lower.endswith(_CKPT_EXTS):
            by_folder[folder]["seeds"].append(fname)
        elif lower == "hparams.yaml":
            by_folder[folder]["has_hparams"] = True
        elif lower == "readme.md":
            by_folder[folder]["has_readme"] = True

    groups: List[Dict[str, Any]] = []
    for folder in sorted(by_folder.keys(), key=lambda f: (f != "", f.lower())):
        info = by_folder[folder]
        seeds = sorted(info["seeds"], key=_natural_sort_key)
        if not seeds:
            continue
        repo_short = repo_id.split("/")[-1] if "/" in repo_id else repo_id
        if folder:
            label = f"{folder} ({len(seeds)} seed{'s' if len(seeds) != 1 else ''})"
            default_local_subdir = os.path.join(repo_short, folder)
        else:
            label = f"{repo_id} — Root ({len(seeds)} seed{'s' if len(seeds) != 1 else ''})"
            default_local_subdir = repo_short
        groups.append({
            "repo_id": repo_id,
            "subfolder": folder,
            "label": label,
            "seeds": seeds,
            "has_hparams": bool(info["has_hparams"]),
            "has_readme": bool(info["has_readme"]),
            "default_local_subdir": default_local_subdir,
        })
    return groups


def list_hf_lora_groups(
    repo_id: str = DEFAULT_HF_LORA_REPO,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query HuggingFace Hub for LoRA checkpoint groups inside ``repo_id``."""
    from huggingface_hub import HfApi

    resolved_token = (token or os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=resolved_token)
    files = api.list_repo_files(repo_id=repo_id, revision=revision, token=resolved_token)
    return group_repo_lora_files(files, repo_id=repo_id)


def download_hf_lora(
    repo_id: str = DEFAULT_HF_LORA_REPO,
    *,
    subfolder: str = "",
    seed_filename: Optional[str] = None,
    all_seeds: bool = True,
    local_dir: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Download HuggingFace LoRA checkpoint(s) + sibling ``hparams.yaml`` into ``local_dir`` (or HF cache)."""
    from huggingface_hub import snapshot_download

    clean_repo = str(repo_id).strip()
    if not clean_repo or "/" not in clean_repo:
        raise ValueError(f"Expected HuggingFace repo_id in 'owner/name' format, got {repo_id!r}.")

    sub = str(subfolder or "").strip().strip("/")
    resolved_token = (token or os.environ.get("HF_TOKEN") or "").strip() or None

    # Resolve exact filenames in the target subfolder so we never pull unrelated files (e.g. splits/ or sibling folders).
    target_files: List[str] = []
    discovered_seeds: List[str] = []
    try:
        groups = list_hf_lora_groups(clean_repo, revision=revision, token=resolved_token)
        match = next((g for g in groups if g["subfolder"] == sub), None)
        if match is not None:
            discovered_seeds = list(match["seeds"])
            prefix = f"{sub}/" if sub else ""
            if all_seeds or not seed_filename:
                for s in discovered_seeds:
                    target_files.append(f"{prefix}{s}")
            else:
                if seed_filename not in discovered_seeds:
                    raise FileNotFoundError(
                        f"Checkpoint '{seed_filename}' not found in '{clean_repo}' subfolder {sub!r}. "
                        f"Available: {discovered_seeds}"
                    )
                target_files.append(f"{prefix}{seed_filename}")
            if match["has_hparams"]:
                target_files.append(f"{prefix}hparams.yaml")
            if match["has_readme"]:
                target_files.append(f"{prefix}README.md")
    except FileNotFoundError:
        raise
    except Exception as exc:
        logging.warning(f"Could not pre-list '{clean_repo}' ({exc}); falling back to pattern download.")

    if not target_files:
        prefix = f"{sub}/" if sub else ""
        if seed_filename and not all_seeds:
            target_files = [f"{prefix}{seed_filename}", f"{prefix}hparams.yaml", f"{prefix}README.md"]
        else:
            target_files = [f"{prefix}*.safetensors", f"{prefix}*.ckpt", f"{prefix}hparams.yaml", f"{prefix}README.md"]

    logging.info(f"Downloading LoRA files from '{clean_repo}' (subfolder={sub or '<root>'}, patterns={target_files})...")
    dl_kwargs: Dict[str, Any] = {
        "repo_id": clean_repo,
        "allow_patterns": target_files,
        "revision": revision,
        "token": resolved_token,
        "force_download": bool(force),
    }
    if local_dir:
        dest_root = Path(local_dir).expanduser().resolve()
        dest_root.mkdir(parents=True, exist_ok=True)
        dl_kwargs["local_dir"] = str(dest_root)

    snap_root = Path(os.path.abspath(snapshot_download(**dl_kwargs)))
    target_dir = Path(os.path.abspath(snap_root / sub)) if sub else snap_root

    available_ckpts = sorted(
        [p.name for p in target_dir.iterdir() if p.is_file() and p.name.lower().endswith(_CKPT_EXTS)],
        key=_natural_sort_key,
    ) if target_dir.is_dir() else []

    if not available_ckpts:
        raise FileNotFoundError(
            f"No .safetensors or .ckpt files were downloaded from '{clean_repo}' (subfolder={sub!r}) into '{target_dir}'."
        )

    if seed_filename and seed_filename in available_ckpts:
        chosen = seed_filename
    elif "lora_seed1.safetensors" in available_ckpts:
        chosen = "lora_seed1.safetensors"
    else:
        chosen = available_ckpts[0]

    # Preserve HF snapshot symlink paths (do NOT .resolve() into ../../blobs/<sha>)
    # so sibling hparams.yaml lookup via os.path.dirname(checkpoint_path) always succeeds.
    ckpt_path = target_dir / chosen
    hp_path = target_dir / "hparams.yaml"
    return {
        "repo_id": clean_repo,
        "subfolder": sub,
        "local_dir": str(target_dir),
        "checkpoint_path": str(ckpt_path),
        "hparams_path": str(hp_path) if hp_path.is_file() else "",
        "available_checkpoints": available_ckpts,
    }


def parse_hf_checkpoint_spec(spec: str) -> Optional[Dict[str, Optional[str]]]:
    """Parse ``hf://owner/repo[@rev][/subfolder][/file.safetensors]`` into components, or return ``None``."""
    if not spec or not isinstance(spec, str):
        return None
    s = spec.strip()
    if not s.lower().startswith("hf://"):
        return None
    body = s[5:].strip().strip("/")
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            f"Invalid HuggingFace checkpoint URI {spec!r}. Expected 'hf://owner/repo[/subfolder][/checkpoint.safetensors]'."
        )
    owner = parts[0]
    repo_part = parts[1]
    revision: Optional[str] = None
    if "@" in repo_part:
        repo_part, revision = repo_part.split("@", 1)
        revision = revision.strip() or None
    repo_id = f"{owner}/{repo_part}"

    rest = parts[2:]
    seed_filename: Optional[str] = None
    if rest and rest[-1].lower().endswith(_CKPT_EXTS):
        seed_filename = rest[-1]
        rest = rest[:-1]
    subfolder = "/".join(rest)
    return {
        "repo_id": repo_id,
        "revision": revision,
        "subfolder": subfolder,
        "seed_filename": seed_filename,
    }


def resolve_checkpoint_spec(
    checkpoint_spec: Optional[str],
    *,
    local_models_root: Optional[str] = None,
    token: Optional[str] = None,
) -> Optional[str]:
    """Resolve a local path or ``hf://...`` checkpoint URI, downloading from HuggingFace when needed."""
    if checkpoint_spec is None:
        return None
    parsed = parse_hf_checkpoint_spec(checkpoint_spec)
    if parsed is None:
        return checkpoint_spec

    local_dir: Optional[str] = None
    if local_models_root:
        repo_short = parsed["repo_id"].split("/")[-1]
        local_dir = str(Path(local_models_root).expanduser().resolve() / repo_short)

    info = download_hf_lora(
        repo_id=str(parsed["repo_id"]),
        subfolder=str(parsed["subfolder"] or ""),
        seed_filename=parsed["seed_filename"],
        all_seeds=(parsed["seed_filename"] is None),
        local_dir=local_dir,
        revision=parsed["revision"],
        token=token,
    )
    return str(info["checkpoint_path"])


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m esm_msr.downloads",
        description="Download ESM3/ESMC base models and HuggingFace LoRA checkpoints for ESM-MSR.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show local cache status for supported base models.")
    p_status.add_argument("--base_model_loc", type=str, default=None, help="Optional custom local base model folder.")
    p_status.add_argument("--json", action="store_true", help="Output status as JSON.")

    p_base = sub.add_parser("base", help="Download a pretrained ESM3 or ESMC base model from HuggingFace.")
    p_base.add_argument(
        "--backbone",
        type=str,
        required=True,
        help="Backbone name: esm3_sm_open_v0, esmc_600m, esmc_6b, or esmc_300m (aliases accepted).",
    )
    p_base.add_argument(
        "--local_dir",
        type=str,
        default=None,
        help="Optional destination folder (default: standard HuggingFace Hub cache, used automatically at inference).",
    )
    p_base.add_argument("--hf_token", type=str, default=None, help="Optional HuggingFace token (defaults to HF_TOKEN env var).")
    p_base.add_argument("--force", action="store_true", help="Force re-download even if already cached.")

    p_lora = sub.add_parser("lora", help="Download ESM-MSR LoRA checkpoint(s) + hparams.yaml from HuggingFace.")
    p_lora.add_argument("--repo_id", type=str, default=DEFAULT_HF_LORA_REPO, help=f"HuggingFace repo ID (default: {DEFAULT_HF_LORA_REPO}).")
    p_lora.add_argument("--subfolder", type=str, default="", help="Optional subfolder inside the HuggingFace repository.")
    p_lora.add_argument("--seed", type=str, default=None, help="Specific checkpoint filename to select/download (e.g. lora_seed1.safetensors).")
    p_lora.add_argument("--all_seeds", action="store_true", help="Download all .safetensors/.ckpt seeds in the target subfolder alongside hparams.yaml.")
    p_lora.add_argument("--local_dir", type=str, default=None, help="Optional destination directory (e.g. LoRA_models/esm-msr).")
    p_lora.add_argument("--revision", type=str, default=None, help="Optional branch/tag/commit revision.")
    p_lora.add_argument("--hf_token", type=str, default=None, help="Optional HuggingFace token (defaults to HF_TOKEN env var).")
    p_lora.add_argument("--force", action="store_true", help="Force re-download even if files already exist.")

    p_list = sub.add_parser("list-loras", help="List available LoRA checkpoint groups in a HuggingFace repo.")
    p_list.add_argument("--repo_id", type=str, default=DEFAULT_HF_LORA_REPO, help=f"HuggingFace repo ID (default: {DEFAULT_HF_LORA_REPO}).")
    p_list.add_argument("--revision", type=str, default=None, help="Optional branch/tag/commit revision.")
    p_list.add_argument("--hf_token", type=str, default=None, help="Optional HuggingFace token.")
    p_list.add_argument("--json", action="store_true", help="Output groups as JSON.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = _build_cli()
    args = parser.parse_args(argv)

    if args.command == "status":
        rows = {}
        for bb, spec in BASE_MODEL_REGISTRY.items():
            cached = find_cached_base_model(bb, local_override=args.base_model_loc)
            rows[bb] = {
                "display_name": spec["display_name"],
                "repo_id": spec["repo_id"],
                "approx_size": spec["approx_size"],
                "cached": cached is not None,
                "path": str(cached) if cached is not None else "",
            }
        if args.json:
            print(json.dumps(rows, indent=2), flush=True)
        else:
            for bb, r in rows.items():
                st = f"CACHED ({r['path']})" if r["cached"] else f"not cached ({r['approx_size']})"
                print(f"{bb:<16} | {r['repo_id']:<38} | {st}", flush=True)
        return 0

    if args.command == "base":
        bb = resolve_backbone(args.backbone)
        path = download_base_model(bb, local_dir=args.local_dir, token=args.hf_token, force=args.force)
        payload = {"kind": "base", "backbone": bb, "path": str(path), "local_dir": bool(args.local_dir)}
        print(f"{DOWNLOAD_DONE_PREFIX}{json.dumps(payload)}", flush=True)
        return 0

    if args.command == "lora":
        res = download_hf_lora(
            repo_id=args.repo_id,
            subfolder=args.subfolder,
            seed_filename=args.seed,
            all_seeds=bool(args.all_seeds or not args.seed),
            local_dir=args.local_dir,
            revision=args.revision,
            token=args.hf_token,
            force=args.force,
        )
        payload = {"kind": "lora", **res}
        print(f"{DOWNLOAD_DONE_PREFIX}{json.dumps(payload)}", flush=True)
        return 0

    if args.command == "list-loras":
        groups = list_hf_lora_groups(repo_id=args.repo_id, revision=args.revision, token=args.hf_token)
        if args.json:
            print(json.dumps(groups, indent=2), flush=True)
        else:
            for g in groups:
                print(f"{g['label']}: {', '.join(g['seeds'])} (hparams={g['has_hparams']})", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
