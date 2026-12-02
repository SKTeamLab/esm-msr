| Ablation | Change from ESM-MSR | Seeds | Tsuboyama test | Tsuboyama singles | Tsuboyama doubles | External singles (10) | PTMUL / PTMUL-D | Domainome low-id | ProteinGym avg |
|---|---|---|---|---|---|---|---|---|---|
| **p0 (reference)** | reference recipe: unmasked WT and MT passes | 1,2,3 | 0.827 | 0.833 | 0.723 | 0.654 | 0.587 | 0.540 | 0.507 |
| *Masking* | | | | | | | | | |
| p1 masked | block_mask_wt/mt 0 -> 1 | 1,2,3 | 0.000 | +0.001 | −0.011 | −0.007 | −0.021 | 0.000 | **−0.005** |
| *Loss* | | | | | | | | | |
| no rank loss | lambda_rank_wt/mt 0.5 -> 0 | 1,2,3 | −0.002 | −0.003 | −0.001 | +0.003 | 0.000 | +0.002 | −0.003 |
| no reg. loss (rank only) | lambda_reg_wt/mt 15 -> 0 (rank loss only) | 1,2,3 | −0.002 | 0.000 | −0.002 | −0.003 | −0.016 | +0.001 | −0.002 |
| rank censor 0 | rank_censor_threshold -1 -> 0 | 1,2,3 | **+0.003** | **+0.002** | +0.004 | −0.001 | −0.002 | **+0.001** | +0.001 |
| no range-tagged cells | Tobit regression without the assay's range-tagged (<-1 / >5) cells | 1,2,3 | −0.002 | 0.000 | −0.003 | −0.001 | −0.013 | **+0.003** | 0.000 |
| MSE (no range-tagged) | Tobit NLL -> plain MSE on ddG, range-tagged cells excluded | 1,2,3 | **−0.004** | **−0.003** | −0.005 | 0.000 | −0.013 | −0.001 | −0.002 |
| sigmoid head + MSE | Tobit NLL -> sigmoid range head + MSE | 1 | −0.001 | 0.000 | −0.005 | +0.004 | −0.010 | **+0.004** | 0.000 |
| naive (MSE, measured TF) | plain MSE + measured teacher-forcing labels + range-tagged excluded + rank censor -1 | 1,2,3 | −0.004 | −0.003 | −0.006 | +0.001 | **−0.018** | 0.000 | −0.001 |
| deep floor (-1, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> -1.0/1.0 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | −0.002 | −0.001 | −0.004 | +0.001 | +0.002 | +0.001 | −0.001 |
| flat floor (0, 0.5) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.0/0.5 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.000 | 0.000 | −0.001 | +0.001 | +0.002 | 0.000 | 0.000 |
| *Architecture* | | | | | | | | | |
| no seq. head | incl_sequence_head_wt/mt True -> False | 1,2,3 | +0.001 | +0.001 | 0.000 | +0.001 | **−0.018** | **+0.005** | 0.000 |
| WT+MT LoRA r1/a2 | lora_rank/alpha_wt & mt -> 1/2 | 1,2,3 | **−0.004** | −0.003 | −0.005 | +0.001 | +0.003 | +0.001 | **−0.003** |
| last 4 layers | LoRA applied only to last 4 transformer layers (last_n_layers_wt/mt = 4) | 1,2,3 | +0.001 | −0.002 | +0.002 | −0.008 | −0.031 | **−0.011** | −0.005 |
| QKV + out_proj only | LoRA targets restricted to attention QKV + out_proj (no MLP) | 1,2,3 | −0.001 | 0.000 | −0.001 | **−0.010** | **−0.035** | **−0.005** | 0.000 |
| *Input & structure* | | | | | | | | | |
| sequence only | sequence_only=True (structure coordinates/tokens omitted) | 1,2,3 | **−0.029** | **−0.040** | −0.037 | **−0.034** | **−0.057** | **−0.018** | **−0.017** |
| pLDDT = 1.0 | default_plddt_one=True (per_res_plddt = 1.0) | 1,2,3 | +0.004 | +0.004 | +0.006 | +0.003 | −0.019 | +0.002 | **−0.004** |
| AF2 pLDDT (infer) | plddt_mode=infer (predicted AF2 per-residue pLDDT) | 1,2,3 | −0.001 | 0.000 | −0.001 | **−0.013** | **−0.048** | **−0.005** | −0.002 |
| *Combined* | | | | | | | | | |
| combined ablations | no range cells + floor (0, 0.5) + rank censor 0 + no pair loss + no seq. head | 1,2,3 | −0.001 | −0.001 | −0.004 | −0.005 | −0.011 | **+0.004** | +0.002 |
| *Cross-masking (evaluation only)* | | | | | | | | | |
| p0, tested masked | FINAL_p0 checkpoint evaluated with independent masking | 1,2,3 | **−0.010** | **−0.009** | −0.028 | −0.006 | **−0.024** | **+0.012** | **−0.005** |
| p1, tested unmasked | FINAL_p1 checkpoint evaluated unmasked | 1,2,3 | −0.005 | **−0.008** | −0.003 | **−0.013** | −0.008 | **−0.018** | **−0.004** |

WT head alone on every row (wt_lora_pred). ESM-MSR row: Spearman ρ (seed mean). Other rows: Δρ = family seed mean − ESM-MSR under the WT head (joint [cluster/assay × 3-seed] bootstrap). Left out: MT-only ablations (no pair loss, MT LoRA rank 2, p1 MT marginal) and epistasis columns. Bold: |Δ| > 2 SE, where SE is the paired bootstrap over proteins / sites / assays with triplicate seeds resampled jointly (B = 100; pooled column seed SD fallback where no bootstrap exists). ‡: fewer seeds than the rest of the row (exact seeds in table_wt_delta.csv). —: not run.
