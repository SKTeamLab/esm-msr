# ESM-MSR LoRA Checkpoints (`LoRA_models/`)

Pretrained **ESM-MSR** LoRA weights are hosted on HuggingFace at [`huggingface.co/sareeves96/esm-msr`](https://huggingface.co/sareeves96/esm-msr) rather than committed to git.

Each base model provides triplicate LoRA weights (3 independent training seeds on the homology-restricted Tsuboyama MegaScale dataset, `splits_oct06_capped`):

- **ESM-MSR** (`ESM3-small-open`, structure + sequence; primary model): `lora_seed{1..3}.safetensors` + `hparams.yaml` at repository root
- **ESMC-600M-MSR** (`ESMC-600M`, sequence-only): `esmc-600m/`
- **ESMC-6B-MSR** (`ESMC-6B`, sequence-only): `esmc-6b/`

## Downloading Checkpoints

- **ChimeraX GUI:** Click **`HF LoRAs...`** beside **`Checkpoint:`** to browse and download checkpoints directly into `LoRA_models/`, or leave the default `hf://sareeves96/esm-msr/lora_seed1.safetensors` URI to auto-download on first run.
- **CLI:** Pass `hf://sareeves96/esm-msr/lora_seed1.safetensors` directly to `--checkpoint_path`, or pre-download locally into this directory:
  ```bash
  python -m esm_msr.downloads lora --repo_id sareeves96/esm-msr --local_dir LoRA_models/esm-msr
  ```

All downloaded subdirectories under `LoRA_models/` are gitignored.
