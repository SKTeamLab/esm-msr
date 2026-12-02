| ESM-MSR against | ρ ESM-MSR | ρ other | Δρ [95% CI] | Domains where ESM-MSR is higher | p one-sided | p one-sided (Bonf) | p two-sided | p two-sided (Bonf) |
|---|---|---|---|---|---|---|---|---|
| Mutate Everything (Stage 1 & Stage 2) | 0.832 | 0.770 | +0.062  [+0.040, +0.080] | 32 / 33 | < 1.0e-03 | 0.003 | < 1.0e-03 | 0.003 |
| ThermoMPNN (& ThermoMPNN-D) | 0.832 | 0.784 | +0.048  [+0.030, +0.065] | 28 / 33 | < 1.0e-03 | 0.003 | < 1.0e-03 | 0.003 |
| SPURS (& SPURS-multi) | 0.832 | 0.801 | +0.031  [+0.010, +0.051] | 30 / 33 | 0.001 | 0.003 | 0.002 | 0.006 |

Homology-Restricted MegaScale test set, all variants (singles and doubles), each model read as deployed (singles version on singles, doubles-trained version on doubles). ρ: mean over test domains of the per-domain Spearman's ρ, seeds averaged; Δρ = ESM-MSR − other. Paired bootstrap over domains and seeds (1,000 draws shared by all models). One-sided p = P(Δρ ≤ 0); two-sided p = twice the smaller tail. Bonferroni over the three comparisons.
