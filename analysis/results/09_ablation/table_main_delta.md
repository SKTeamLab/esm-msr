| Ablation | Change from ESM-MSR | Seeds | Tsuboyama test | Tsuboyama doubles | Epistasis beyond ρ | Epistasis cell mag. | External singles (10) | PTMUL / PTMUL-D | Domainome low-id | ProteinGym avg |
|---|---|---|---|---|---|---|---|---|---|---|
| **p0 (reference)** | reference recipe: unmasked WT and MT passes | 1,2,3 | 0.845 | 0.777 | 0.487 | 0.191 | 0.654 | 0.594 | 0.540 | 0.507 |
| *Readout (evaluation only)* | | | | | | | | | | |
| ESM-MSR (WT-view only) | WT-view adapter only (wt_lora_pred on every variant) | 1,2,3 | **−0.018** | **−0.054** | — | — | 0.000 | −0.007 | 0.000 | 0.000 |
| *Masking* | | | | | | | | | | |
| p1 masked | block_mask_wt/mt 0 -> 1 | 1,2,3 | **−0.010** | **−0.030** | +0.015 | +0.025 | −0.007 | −0.025 | 0.000 | **−0.004** |
| p1 MT marginal | p1 + MT pass marginal | 1,2,3 | **−0.009** | **−0.056** | −0.056 | **−0.191** | **−0.010** | −0.034 | +0.001 | — |
| *Loss* | | | | | | | | | | |
| no pair loss | block_pair_weight 0.38 -> 0 | 1,2,3 | −0.002 | −0.009 | −0.071 | +0.003 | +0.001 | +0.004 | −0.001 | — |
| no rank loss | lambda_rank_wt/mt 0.5 -> 0 | 1,2,3 | −0.005 | −0.012 | −0.045 | −0.018 | +0.003 | 0.000 | +0.002 | — |
| no reg. loss (rank only) | lambda_reg_wt/mt 15 -> 0 (rank loss only) | 1,2,3 | +0.001 | −0.009 | −0.123 | +0.019 | −0.003 | −0.011 | +0.001 | — |
| rank censor 0 | rank_censor_threshold -1 -> 0 | 1,2,3 | −0.001 | −0.005 | −0.052 | +0.006 | −0.001 | +0.006 | **+0.001** | — |
| no range-tagged cells | Tobit regression without the assay's range-tagged (<-1 / >5) cells | 1,2,3 | −0.002 | −0.005 | −0.031 | +0.014 | −0.001 | −0.006 | **+0.003** | — |
| MSE (no range-tagged) | Tobit NLL -> plain MSE on ddG, range-tagged cells excluded | 1,2,3 | **−0.004** | −0.006 | −0.026 | +0.007 | 0.000 | −0.006 | −0.001 | — |
| naive (MSE, measured TF) | plain MSE + measured teacher-forcing labels + range-tagged excluded + rank censor -1 | 1,2,3 | −0.002 | −0.004 | −0.044 | +0.019 | +0.001 | −0.006 | 0.000 | — |
| deep floor (-1, 1) | Tobit floor mu_f/sigma_f -0.14/0.5 -> -1.0/1.0 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | −0.002 | −0.005 | −0.027 | +0.007 | +0.001 | +0.005 | +0.001 | — |
| flat floor (0, 0.5) | Tobit floor mu_f/sigma_f -0.14/0.5 -> 0.0/0.5 (also the posterior teacher-forcing label); sigma_y unchanged | 1,2,3 | 0.000 | −0.002 | −0.005 | +0.005 | +0.001 | +0.005 | 0.000 | — |
| *Architecture* | | | | | | | | | | |
| no seq. head | incl_sequence_head_wt/mt True -> False | 1,2,3 | −0.003 | −0.015 | −0.021 | −0.002 | +0.001 | −0.008 | **+0.005** | — |
| MT LoRA r2 | lora_rank/alpha_mt 16/16 -> 2/4 | 1,2,3 | **−0.008** | −0.025 | −0.063 | −0.002 | −0.001 | −0.002 | **+0.002** | — |
| WT+MT LoRA r1/a2 | lora_rank/alpha_wt & mt -> 1/2 | 1,2,3 | **−0.011** | −0.035 | −0.024 | −0.001 | +0.001 | +0.005 | +0.001 | — |
| last 4 layers | LoRA applied only to last 4 transformer layers (last_n_layers_wt/mt = 4) | 1,2,3 | −0.008 | −0.030 | **−0.090** | +0.007 | −0.008 | −0.015 | **−0.011** | — |
| QKV + out_proj only | LoRA targets restricted to attention QKV + out_proj (no MLP) | 1,2,3 | −0.004 | −0.022 | −0.017 | +0.007 | **−0.010** | −0.008 | **−0.005** | — |
| *Input & structure* | | | | | | | | | | |
| sequence only | sequence_only=True (structure coordinates/tokens omitted) | 1,2,3 | **−0.028** | −0.058 | **−0.251** | −0.040 | **−0.034** | **−0.058** | **−0.018** | — |
| pLDDT = 1.0 | default_plddt_one=True (per_res_plddt = 1.0) | 1,2,3 | +0.002 | +0.009 | −0.045 | −0.002 | +0.003 | −0.008 | +0.002 | — |
| AF2 pLDDT (infer) | plddt_mode=infer (predicted AF2 per-residue pLDDT) | 1,2,3 | +0.001 | −0.002 | −0.041 | +0.013 | **−0.013** | **−0.036** | **−0.005** | — |
| *Combined* | | | | | | | | | | |
| combined ablations | no range cells + floor (0, 0.5) + rank censor 0 + no pair loss + no seq. head | 1,2,3 | −0.002 | −0.009 | −0.064 | −0.005 | −0.005 | +0.002 | **+0.004** | — |
| *Cross-masking (evaluation only)* | | | | | | | | | | |
| ESM-MSR, tested masked | ESM-MSR checkpoint evaluated with independent masking | 1,2,3 | **−0.025** | **−0.073** | −0.048 | +0.019 | −0.006 | −0.020 | **+0.012** | — |
| Indep. mask., tested unmasked | Independent-masking checkpoint evaluated unmasked | 1,2,3 | **−0.026** | **−0.048** | −0.021 | −0.029 | **−0.013** | −0.016 | **−0.018** | — |

ESM-MSR row: Spearman's ρ (seed mean; seeds listed). Other rows: Δρ = family seed mean − ESM-MSR under the deployed readout (WT head on singles-only sets, ½(MT + WT) where multi-mutants are scored, including the 47 multi-mutant held-out ProteinGym assays of 176; — where a multi-mutant combined run was not executed). Bold: |Δ| > 2 SE, where SE is the paired bootstrap over proteins / sites / assays with triplicate seeds resampled jointly (B = 100; pooled column seed SD fallback where no bootstrap exists). Epistasis columns: comb(AB) − WT(A) − WT(B) vs measured δΔΔG on the 12,455 Homology-Restricted MegaScale test doubles with both singles measured (beyond ρ = Spearman above global saturation curve; cell mag. = double-centered complete-block residuals across the 13 test domains). ‡: fewer seeds than the rest of the row (exact seeds in table_main_delta.csv). —: not run.
