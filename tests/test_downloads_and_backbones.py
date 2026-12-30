"""Offline unit tests for HuggingFace base-model/LoRA downloads, cache detection, and ESMC-600M/6B CLI support."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from esm_msr import downloads, inference as inf_mod


def _load_fast_doubles_module():
    fd_path = Path(__file__).resolve().parents[1] / "ChimeraX-ESM_MSR" / "src" / "fast_doubles.py"
    spec = importlib.util.spec_from_file_location("_test_fast_doubles_mod", fd_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Base model registry & cache detection
# ---------------------------------------------------------------------------


def test_base_model_registry_contains_esm3_and_esmc_models():
    expected = {"esm3_sm_open_v0", "esmc_600m", "esmc_6b", "esmc_300m"}
    assert expected.issubset(downloads.BASE_MODEL_REGISTRY.keys())
    assert downloads.BASE_MODEL_REGISTRY["esm3_sm_open_v0"]["repo_id"] == "biohub/esm3-sm-open-v1"
    assert "EvolutionaryScale/esm3-sm-open-v1" in downloads.BASE_MODEL_REGISTRY["esm3_sm_open_v0"]["alt_repo_ids"]
    assert downloads.BASE_MODEL_REGISTRY["esmc_600m"]["repo_id"] == "biohub/esmc-600m-2024-12"
    assert "EvolutionaryScale/esmc-600m-2024-12" in downloads.BASE_MODEL_REGISTRY["esmc_600m"]["alt_repo_ids"]
    assert downloads.BASE_MODEL_REGISTRY["esmc_6b"]["repo_id"] == "biohub/esmc-6b-2024-12"
    assert downloads.BASE_MODEL_REGISTRY["esmc_300m"]["repo_id"] == "biohub/esmc-300m-2024-12"
    assert downloads.BASE_MODEL_REGISTRY["esm3_sm_open_v0"]["sequence_only"] is False
    assert downloads.BASE_MODEL_REGISTRY["esmc_600m"]["sequence_only"] is True
    assert downloads.BASE_MODEL_REGISTRY["esmc_6b"]["sequence_only"] is True


def test_is_complete_esmc_6b_dir_remapped_and_sharded(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert not downloads.is_complete_esmc_6b_dir(empty_dir)

    # 1. Single-file remapped bf16 layout
    remapped = tmp_path / "remapped"
    remapped.mkdir()
    (remapped / "esmc_6b_bf16_remapped.safetensors").write_bytes(b"stub")
    assert downloads.is_complete_esmc_6b_dir(remapped)
    assert downloads.is_complete_base_model_dir("esmc_6b", remapped)

    # 2. Sharded HF layout: missing shard -> False, complete shards -> True
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    idx = {
        "weight_map": {
            "layer0.weight": "model-00001-of-00002.safetensors",
            "layer1.weight": "model-00002-of-00002.safetensors",
        }
    }
    (sharded / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
    (sharded / "model-00001-of-00002.safetensors").write_bytes(b"s1")
    assert not downloads.is_complete_esmc_6b_dir(sharded)

    (sharded / "model-00002-of-00002.safetensors").write_bytes(b"s2")
    assert downloads.is_complete_esmc_6b_dir(sharded)
    assert downloads.is_complete_base_model_dir("esmc-6b", sharded)


def test_find_cached_base_model_across_hf_cache_alt_repo_env_and_override(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_hub = tmp_path / "hf_hub"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_hub))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("ESMC6B_DIR", raising=False)

    # Initially nothing cached
    assert downloads.find_cached_base_model("esm3_sm_open_v0") is None
    assert downloads.find_cached_base_model("esmc_600m") is None
    assert downloads.find_cached_base_model("esmc_6b") is None

    # 1. ESM3 under alt_repo_ids (biohub/esm3-sm-open-v1)
    esm3_snap = fake_hub / "models--biohub--esm3-sm-open-v1" / "snapshots" / "rev1"
    (esm3_snap / "data" / "weights").mkdir(parents=True)
    (esm3_snap / "data" / "weights" / "esm3_sm_open_v1.pth").write_bytes(b"w")
    assert downloads.find_cached_base_model("esm3_sm_open_v0") is None  # missing structure encoder
    (esm3_snap / "data" / "weights" / "esm3_structure_encoder_v0.pth").write_bytes(b"s")
    assert downloads.find_cached_base_model("esm3_sm_open_v0") == esm3_snap.resolve()

    # 2. ESMC-600M via local_override pointing to nested .pth file (parent climbing)
    custom_600 = tmp_path / "custom_esmc600"
    pth_600 = custom_600 / "data" / "weights" / "esmc_600m_2024_12_v0.pth"
    pth_600.parent.mkdir(parents=True)
    pth_600.write_bytes(b"600m")
    assert downloads.find_cached_base_model("esmc_600m", local_override=str(pth_600)) == custom_600.resolve()
    assert downloads.find_cached_base_model("esmc_600m", local_override=str(custom_600 / "data")) == custom_600.resolve()

    # 3. ESMC-6B via ESMC6B_DIR env var
    env_6b = tmp_path / "esmc6b_env"
    env_6b.mkdir()
    (env_6b / "esmc_6b_bf16_remapped.safetensors").write_bytes(b"6b")
    monkeypatch.setenv("ESMC6B_DIR", str(env_6b))
    assert downloads.find_cached_base_model("esmc_6b") == env_6b.resolve()


# ---------------------------------------------------------------------------
# HuggingFace LoRA grouping, URI parsing & mocked downloads / CLI
# ---------------------------------------------------------------------------


def test_group_repo_lora_files_sorts_naturally_and_skips_non_ckpt_folders():
    files = [
        "README.md",
        "hparams.yaml",
        "lora_seed10.safetensors",
        "lora_seed2.safetensors",
        "lora_seed1.safetensors",
        "splits/splits_oct06_capped.pkl",
        "esmc_600m/hparams.yaml",
        "esmc_600m/lora_seed3.safetensors",
        "esmc_600m/lora_seed1.safetensors",
        "esmc_6b/lora_seed1.ckpt",
    ]
    groups = downloads.group_repo_lora_files(files, repo_id="sareeves96/esm-msr")
    assert [g["subfolder"] for g in groups] == ["", "esmc_600m", "esmc_6b"]
    assert groups[0]["seeds"] == ["lora_seed1.safetensors", "lora_seed2.safetensors", "lora_seed10.safetensors"]
    assert groups[0]["has_hparams"] is True
    assert groups[0]["has_readme"] is True
    assert groups[1]["seeds"] == ["lora_seed1.safetensors", "lora_seed3.safetensors"]
    assert groups[1]["has_hparams"] is True
    assert groups[2]["seeds"] == ["lora_seed1.ckpt"]
    assert groups[2]["has_hparams"] is False


def test_parse_hf_checkpoint_spec_variants():
    assert downloads.parse_hf_checkpoint_spec("LoRA_models/esm-msr-small/lora_seed1.safetensors") is None
    assert downloads.parse_hf_checkpoint_spec("") is None

    p1 = downloads.parse_hf_checkpoint_spec("hf://sareeves96/esm-msr")
    assert p1 == {"repo_id": "sareeves96/esm-msr", "revision": None, "subfolder": "", "seed_filename": None}

    p2 = downloads.parse_hf_checkpoint_spec("hf://sareeves96/esm-msr/lora_seed2.safetensors")
    assert p2 == {
        "repo_id": "sareeves96/esm-msr",
        "revision": None,
        "subfolder": "",
        "seed_filename": "lora_seed2.safetensors",
    }

    p3 = downloads.parse_hf_checkpoint_spec("hf://sareeves96/esm-msr@main/esmc_600m/lora_seed3.safetensors")
    assert p3 == {
        "repo_id": "sareeves96/esm-msr",
        "revision": "main",
        "subfolder": "esmc_600m",
        "seed_filename": "lora_seed3.safetensors",
    }

    with pytest.raises(ValueError, match="Invalid HuggingFace checkpoint URI"):
        downloads.parse_hf_checkpoint_spec("hf://only_owner")


def test_download_base_model_and_cli_emits_download_done(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("ESMC6B_DIR", raising=False)

    dl_calls = []

    def _fake_snapshot_download(**kwargs):
        dl_calls.append(kwargs)
        dest = Path(kwargs.get("local_dir") or (tmp_path / "hub_snap_600m"))
        (dest / "data" / "weights").mkdir(parents=True, exist_ok=True)
        (dest / "data" / "weights" / "esmc_600m_2024_12_v0.pth").write_bytes(b"ok")
        return str(dest)

    with patch("huggingface_hub.snapshot_download", side_effect=_fake_snapshot_download):
        rc = downloads.main(["base", "--backbone", "esmc_600m", "--local_dir", str(tmp_path / "out_600m")])
    assert rc == 0
    assert len(dl_calls) == 1
    assert dl_calls[0]["repo_id"] == "biohub/esmc-600m-2024-12"

    out = capsys.readouterr().out
    done_lines = [ln for ln in out.splitlines() if ln.startswith(downloads.DOWNLOAD_DONE_PREFIX)]
    assert len(done_lines) == 1
    payload = json.loads(done_lines[0][len(downloads.DOWNLOAD_DONE_PREFIX):])
    assert payload["kind"] == "base"
    assert payload["backbone"] == "esmc_600m"
    assert Path(payload["path"]).resolve() == (tmp_path / "out_600m").resolve()

    # Running again without --force reuses cached folder without calling snapshot_download
    with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("should not re-download")):
        p_cached = downloads.download_base_model("esmc_600m", local_dir=str(tmp_path / "out_600m"))
    assert p_cached == (tmp_path / "out_600m").resolve()


def test_download_hf_lora_scopes_allow_patterns_and_resolve_spec(tmp_path, capsys):
    fake_files = [
        "hparams.yaml",
        "README.md",
        "lora_seed1.safetensors",
        "lora_seed2.safetensors",
        "splits/splits_oct06_capped.pkl",
        "esmc_600m/hparams.yaml",
        "esmc_600m/lora_seed1.safetensors",
    ]
    seen_kwargs = []

    def _fake_snapshot_download(**kwargs):
        seen_kwargs.append(kwargs)
        dest = Path(kwargs.get("local_dir") or (tmp_path / "hf_snap"))
        dest.mkdir(parents=True, exist_ok=True)
        for pat in kwargs["allow_patterns"]:
            fp = dest / pat
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text("backbone: esmc_600m\n" if pat.endswith("hparams.yaml") else "stub", encoding="utf-8")
        return str(dest)

    with (
        patch("huggingface_hub.HfApi.list_repo_files", return_value=fake_files),
        patch("huggingface_hub.snapshot_download", side_effect=_fake_snapshot_download),
    ):
        rc = downloads.main([
            "lora",
            "--repo_id", "sareeves96/esm-msr",
            "--subfolder", "esmc_600m",
            "--seed", "lora_seed1.safetensors",
            "--local_dir", str(tmp_path / "dl_lora"),
        ])
        assert rc == 0
        assert seen_kwargs[-1]["allow_patterns"] == ["esmc_600m/lora_seed1.safetensors", "esmc_600m/hparams.yaml"]
        assert "splits/splits_oct06_capped.pkl" not in seen_kwargs[-1]["allow_patterns"]

        out = capsys.readouterr().out
        done_line = [ln for ln in out.splitlines() if ln.startswith(downloads.DOWNLOAD_DONE_PREFIX)][-1]
        payload = json.loads(done_line[len(downloads.DOWNLOAD_DONE_PREFIX):])
        assert payload["kind"] == "lora"
        assert payload["checkpoint_path"].endswith("esmc_600m/lora_seed1.safetensors")
        assert payload["hparams_path"].endswith("esmc_600m/hparams.yaml")

        # resolve_checkpoint_spec with hf:// URI (root repo, all seeds)
        resolved = downloads.resolve_checkpoint_spec(
            "hf://sareeves96/esm-msr/lora_seed2.safetensors",
            local_models_root=str(tmp_path / "models_root"),
        )
        assert resolved.endswith("lora_seed2.safetensors")
        assert Path(resolved).is_file()
        assert seen_kwargs[-1]["allow_patterns"] == ["lora_seed2.safetensors", "hparams.yaml", "README.md"]


def test_downloads_cli_status_and_list_loras_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("ESMC6B_DIR", raising=False)

    assert downloads.main(["status", "--json"]) == 0
    status_data = json.loads(capsys.readouterr().out)
    assert set(status_data.keys()) == {"esm3_sm_open_v0", "esmc_600m", "esmc_6b", "esmc_300m"}
    assert all(v["cached"] is False for v in status_data.values())

    with patch(
        "huggingface_hub.HfApi.list_repo_files",
        return_value=["hparams.yaml", "lora_seed1.safetensors", "lora_seed2.safetensors"],
    ):
        assert downloads.main(["list-loras", "--repo_id", "sareeves96/esm-msr", "--json"]) == 0
    groups = json.loads(capsys.readouterr().out)
    assert len(groups) == 1
    assert groups[0]["seeds"] == ["lora_seed1.safetensors", "lora_seed2.safetensors"]


# ---------------------------------------------------------------------------
# inference.py configure_base_model_location & fast_doubles.py --backbone / hf://
# ---------------------------------------------------------------------------


def test_configure_base_model_location_esmc6b_and_pth(tmp_path, monkeypatch):
    orig_cwd = os.getcwd()
    monkeypatch.delenv("ESMC6B_DIR", raising=False)
    monkeypatch.delenv("INFRA_PROVIDER", raising=False)

    # 1. ESMC-6B snapshot sets ESMC6B_DIR and does not chdir
    esmc6b = tmp_path / "my_esmc6b"
    esmc6b.mkdir()
    (esmc6b / "esmc_6b_bf16_remapped.safetensors").write_bytes(b"6b")
    prev = inf_mod.configure_base_model_location(str(esmc6b), backbone="esmc_6b")
    assert prev is None
    assert os.environ["ESMC6B_DIR"] == str(esmc6b.resolve())
    assert os.getcwd() == orig_cwd

    # 2. ESMC-600M data/weights/*.pth chdirs and returns prev_cwd for restoration
    esmc600 = tmp_path / "my_esmc600"
    (esmc600 / "data" / "weights").mkdir(parents=True)
    (esmc600 / "data" / "weights" / "esmc_600m_2024_12_v0.pth").write_bytes(b"600m")
    prev = inf_mod.configure_base_model_location(str(esmc600), backbone="esmc_600m")
    try:
        assert prev == orig_cwd
        assert os.environ["INFRA_PROVIDER"] == "1"
        assert Path(os.getcwd()).resolve() == esmc600.resolve()
    finally:
        if prev is not None:
            os.chdir(prev)

    # 3. Passing ESMC-600M folder while requesting ESMC-6B raises clear error
    with pytest.raises(AssertionError, match="Could not locate ESMC-6B weights"):
        inf_mod.configure_base_model_location(str(esmc600), backbone="esmc_6b")


def test_fast_doubles_forwards_backbone_and_preserves_hf_uri():
    fd = _load_fast_doubles_module()
    parser = fd._build_arg_parser()

    args = parser.parse_args([
        "--repo_dir", ".",
        "--pdb_file", "a.pdb",
        "--output_csv", "out.csv",
        "--backbone", "esmc_6b",
        "--zero_shot",
    ])
    common = fd._common_model_args(args)
    assert "--backbone" in common and common[common.index("--backbone") + 1] == "esmc_6b"
    assert "--zero_shot" in common

    args_hf = parser.parse_args([
        "--repo_dir", ".",
        "--pdb_file", "a.pdb",
        "--output_csv", "out.csv",
        "--backbone", "esmc_600m",
        "--checkpoint_path", "hf://sareeves96/esm-msr/lora_seed1.safetensors",
    ])
    common_hf = fd._common_model_args(args_hf)
    assert common_hf[common_hf.index("--checkpoint_path") + 1] == "hf://sareeves96/esm-msr/lora_seed1.safetensors"
    assert common_hf[common_hf.index("--backbone") + 1] == "esmc_600m"


def test_download_hf_lora_preserves_hf_snapshot_symlinks_for_sibling_hparams(tmp_path):
    """Regression test: HF Hub snapshots symlink files into ../../blobs/<sha>; must NOT dereference into blobs/."""
    blobs = tmp_path / "models--sareeves96--esm-msr" / "blobs"
    snap = tmp_path / "models--sareeves96--esm-msr" / "snapshots" / "rev123"
    blobs.mkdir(parents=True)
    (snap / "esmc-600m").mkdir(parents=True)

    blob_ckpt = blobs / "deadbeef_ckpt"
    blob_hp = blobs / "cafebabe_hp"
    blob_ckpt.write_bytes(b"stub_safetensors")
    blob_hp.write_text("backbone: esmc_600m\n", encoding="utf-8")

    os.symlink(blob_ckpt, snap / "esmc-600m" / "lora_seed1.safetensors")
    os.symlink(blob_hp, snap / "esmc-600m" / "hparams.yaml")

    with (
        patch("huggingface_hub.HfApi.list_repo_files", return_value=["esmc-600m/lora_seed1.safetensors", "esmc-600m/hparams.yaml"]),
        patch("huggingface_hub.snapshot_download", return_value=str(snap)),
    ):
        resolved = downloads.resolve_checkpoint_spec("hf://sareeves96/esm-msr/esmc-600m/lora_seed1.safetensors")

    assert resolved == str((snap / "esmc-600m" / "lora_seed1.safetensors"))
    assert "blobs" not in resolved
    assert os.path.isfile(os.path.join(os.path.dirname(resolved), "hparams.yaml"))
