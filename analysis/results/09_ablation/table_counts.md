| family | label | n_cells | sig_better | sig_worse |
| --- | --- | --- | --- | --- |
| FINAL_p1 | Independent single-site masking | 46 | 2 | 11 |
| FINAL_p1_marg | WT independent + MT marginal | 43 | 0 | 15 |
| FINAL_p0_pw0 | No pair loss | 43 | 0 | 1 |
| FINAL_p0_norank | No rank loss | 43 | 0 | 4 |
| FINAL_p0_noreg | No regression loss (rank only) | 43 | 0 | 1 |
| FINAL_p0_rcthr0 | Rank censor threshold 0 | 43 | 4 | 1 |
| FINAL_p0_norange | Exclude range-tagged cells | 43 | 2 | 0 |
| FINAL_p0_mse | Plain MSE (no Tobit NLL) | 43 | 1 | 8 |
| FINAL_p0_sigmoid_mse | Sigmoid range head + MSE | 43 | 3 | 4 |
| FINAL_p0_naive | Naive (MSE, measured TF) | 43 | 1 | 7 |
| FINAL_p0_deepfloor | Deep floor (−1, 1) | 43 | 0 | 1 |
| FINAL_p0_floor0 | Flat floor (0, 0.5) | 43 | 1 | 0 |
| FINAL_p0_noseqhwm | No sequence head | 43 | 2 | 2 |
| FINAL_p0_r2a4 | MT LoRA rank 2 / alpha 4 | 43 | 2 | 7 |
| FINAL_p0_r1a2 | WT+MT LoRA rank 1 / alpha 2 | 43 | 0 | 9 |
| FINAL_p0_last4 | Last 4 layers LoRA | 43 | 0 | 9 |
| FINAL_p0_qkv_outproj | QKV + out_proj LoRA only | 43 | 0 | 14 |
| FINAL_p0_seqonly | Sequence only (no structure) | 43 | 0 | 30 |
| FINAL_p0_plddt1 | pLDDT = 1.0 | 43 | 0 | 3 |
| FINAL_p0_plddt_infer | Predicted AF2 pLDDT | 43 | 0 | 12 |
| FINAL_p0_bestabl | Combined ablations | 43 | 3 | 4 |
| FINAL_p0_mega | Full MegaScale split | 31 | 3 | 1 |
