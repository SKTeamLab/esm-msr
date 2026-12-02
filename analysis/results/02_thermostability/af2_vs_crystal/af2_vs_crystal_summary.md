# AlphaFold2 vs. Crystal Structures on External Thermostability Benchmarks (ESM-MSR (3 seeds))

Matched evaluation of ColabFold AF2 structures (762 unique WT sequences, 5 models, 3 recycles, Amber relax) against experimental crystal structures across all 12 external thermostability sets (25,632 rows; canonical deployed head: WT-view on single-mutant sets, Dual-view on PTMUL / PTMUL-D; seeds 1–3 averaged; joint [mutation × seed] multinomial bootstrap, $B = 100$, two-sided $p$-values with Bonferroni adjustment across 12 sets).

| Dataset | n | Head | Crystal ρ [95% CI] | AF2 ρ [95% CI] | Δρ (AF2 − Cryst.) [95% CI] | p | p_Bonf | Crystal / AF2 r | Crystal / AF2 RMSE | ρ(AF2, Cryst.) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K2369 | 2,369 | WT-view | 0.719 [0.694, 0.745] | 0.727 [0.703, 0.752] | +0.008 [+0.002, +0.014] | <10^-2 | 0.119 | 0.755 / 0.753 | 1.062 / 1.084 | 0.984 | Main-text, single; ⊂ K3822 |
| K3822 | 3,822 | WT-view | 0.722 [0.704, 0.740] | 0.731 [0.714, 0.750] | +0.010 [+0.006, +0.015] | <10^-2 | 0.119 | 0.744 / 0.748 | 1.048 / 1.043 | 0.982 | Additional, single; ⊃ K2369 |
| PTMUL | 914 | Dual-view | 0.591 [0.536, 0.636] | 0.570 [0.512, 0.619] | −0.021 [−0.029, −0.010] | <10^-2 | 0.119 | 0.598 / 0.585 | 1.889 / 1.944 | 0.982 | Main-text, multi; ⊃ PTMUL-D |
| PTMUL-D | 536 | Dual-view | 0.596 [0.541, 0.642] | 0.556 [0.494, 0.606] | −0.040 [−0.057, −0.022] | <10^-2 | 0.119 | 0.549 / 0.516 | 1.882 / 1.945 | 0.972 | Additional, multi; ⊂ PTMUL |
| Q3421 | 3,421 | WT-view | 0.618 [0.589, 0.642] | 0.612 [0.583, 0.637] | −0.005 [−0.012, +0.002] | 0.140 | 1.000 | 0.542 / 0.536 | 1.662 / 1.680 | 0.980 | Main-text, single; 98% in S8754 |
| S461 | 461 | WT-view | 0.768 [0.729, 0.805] | 0.773 [0.726, 0.808] | +0.004 [−0.019, +0.021] | 0.720 | 1.000 | 0.767 / 0.765 | 0.839 / 0.816 | 0.963 | Main-text, single; ⊂ S669 |
| S571 | 571 | WT-view | 0.415 [0.324, 0.484] | 0.417 [0.331, 0.486] | +0.002 [−0.015, +0.019] | 0.760 | 1.000 | 0.325 / 0.329 | 9.030 / 8.975°C | 0.969 | Additional, single; ΔTm (°C) |
| S669 | 669 | WT-view | 0.536 [0.484, 0.597] | 0.533 [0.485, 0.603] | −0.003 [−0.020, +0.009] | 0.980 | 1.000 | 0.489 / 0.489 | 1.444 / 1.463 | 0.967 | Additional, single; ⊃ S461 |
| S783 | 783 | WT-view | 0.707 [0.658, 0.748] | 0.701 [0.648, 0.743] | −0.006 [−0.015, +0.001] | 0.060 | 0.720 | 0.733 / 0.735 | 1.376 / 1.355 | 0.989 | Main-text, single; 90% in S8754 |
| S2648 | 2,648 | WT-view | 0.664 [0.645, 0.689] | 0.659 [0.638, 0.685] | −0.006 [−0.013, +0.001] | 0.140 | 1.000 | 0.634 / 0.625 | 1.147 / 1.184 | 0.979 | Main-text, single; ⊂ S8754 |
| S8754 | 8,754 | WT-view | 0.617 [0.602, 0.632] | 0.617 [0.601, 0.631] | −0.001 [−0.004, +0.003] | 0.640 | 1.000 | 0.599 / 0.596 | 1.593 / 1.607 | 0.984 | Main-text, single; ⊃ S2648, Ssym-dir |
| Ssym | 684 | WT-view | 0.778 [0.739, 0.816] | 0.754 [0.710, 0.797] | −0.024 [−0.041, −0.010] | <10^-2 | 0.119 | 0.790 / 0.772 | 1.156 / 1.194 | 0.980 | Main-text, single; 342 dir + 342 rev |
| **Mean (10 single-mutant sets)** | 24,182 | WT-view | 0.654 [0.636, 0.669] | 0.652 [0.633, 0.667] | −0.002 [−0.005, +0.002] | 0.340 | — | 0.638 / 0.635 | 1.259 / 1.270 | 0.978 | Unweighted macro-mean (RMSE excl. S571) |
| **Mean (8 main-text sets)** | 20,034 | Deployed | 0.683 [0.671, 0.697] | 0.676 [0.664, 0.690] | −0.006 [−0.010, −0.003] | <10^-2 | — | 0.677 / 0.671 | 1.340 / 1.358 | 0.980 | Fig. 3a cohort (excl. S571, S669, K3822, PTMUL-D) |
| **Mean (2 multi-mutant sets)** | 1,450 | Dual-view | 0.594 [0.548, 0.629] | 0.563 [0.524, 0.600] | −0.030 [−0.040, −0.020] | <10^-2 | — | 0.574 / 0.550 | 1.886 / 1.945 | 0.977 | PTMUL & PTMUL-D |
| **Mean (all 12 sets)** | 25,632 | Deployed | 0.644 [0.630, 0.657] | 0.637 [0.623, 0.650] | −0.007 [−0.010, −0.003] | <10^-2 | — | 0.627 / 0.621 | 1.373 / 1.392 | 0.978 | All 12 external benchmarks (RMSE excl. S571) |
