# ESM-MSR LoRA Checkpoints (`LoRA_models/`)

Pretrained **ESM-MSR** LoRA weights are hosted on HuggingFace at [`huggingface.co/sareeves96/esm-msr`](https://huggingface.co/sareeves96/esm-msr) (and permanently archived in Zenodo v1.0.0 at [`10.5281/zenodo.25542415`](https://doi.org/10.5281/zenodo.25542415), Concept DOI [`10.5281/zenodo.21539277`](https://doi.org/10.5281/zenodo.21539277)) rather than committed to git.

Each release model provides triplicate LoRA weights (3 independent training seeds on the homology-restricted Tsuboyama MegaScale dataset, `splits_oct06_capped`):

- **ESM-MSR** ([`ESM3-small-open`](https://huggingface.co/biohub/esm3-sm-open-v1), structure + sequence; primary model, WT rank 2 / MT rank 16): `lora_seed{1..3}.safetensors` + `hparams.yaml` at repository root
- **ESM-MSR-small** ([`ESM3-small-open`](https://huggingface.co/biohub/esm3-sm-open-v1), structure + sequence; compact WT/MT rank-2 adapter): `esm-msr-small/`
- **ESMC-600M-MSR** (`ESMC-600M`, sequence-only): `esmc-600m/`
- **ESMC-6B-MSR** (`ESMC-6B`, sequence-only): `esmc-6b/`

## Downloading Checkpoints

- **ChimeraX GUI:** Click **`HF LoRAs...`** beside **`Checkpoint:`** to browse and download checkpoints directly into `LoRA_models/`, or leave the default `hf://sareeves96/esm-msr/lora_seed1.safetensors` URI to auto-download on first run.
- **CLI:** Pass `hf://sareeves96/esm-msr/lora_seed1.safetensors` (or `hf://sareeves96/esm-msr/esm-msr-small/lora_seed1.safetensors`) directly to `--checkpoint_path`, or pre-download locally into this directory:
  ```bash
  python -m esm_msr.downloads lora --repo_id sareeves96/esm-msr --local_dir LoRA_models/esm-msr
  python -m esm_msr.downloads lora --repo_id sareeves96/esm-msr --subfolder esm-msr-small --local_dir LoRA_models/esm-msr-small
  ```

All downloaded subdirectories under `LoRA_models/` are gitignored.
