# AlphaFold2 vs. Crystal Structures on External Thermostability Benchmarks (ESM-MSR (FINAL_p0, 3 seeds))

Matched evaluation of ColabFold AF2 structures (762 unique WT sequences, 5 models, 3 recycles, Amber relax) against experimental crystal structures across all 12 external thermostability sets (25,632 rows; canonical deployed head: WT-view on single-mutant sets, Dual-view on PTMUL / PTMUL-D; seeds 1–3 averaged; joint [mutation × seed] multinomial bootstrap, $B = 10,000$, two-sided $p$-values with Bonferroni adjustment across 12 sets).

| Dataset | n | Head | Crystal ρ [95% CI] | AF2 ρ [95% CI] | Δρ (AF2 − Cryst.) [95% CI] | p | p_Bonf | Crystal / AF2 r | Crystal / AF2 RMSE | ρ(AF2, Cryst.) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K2369 | 2,369 | WT-view | 0.719 [0.695, 0.741] | 0.727 [0.704, 0.749] | +0.008 [+0.003, +0.014] | 0.004 | 0.050 | 0.755 / 0.753 | 1.062 / 1.084 | 0.984 | Main-text, single; ⊂ K3822 |
| K3822 | 3,822 | WT-view | 0.722 [0.703, 0.739] | 0.731 [0.713, 0.749] | +0.010 [+0.005, +0.014] | <10^-4 | 0.001 | 0.744 / 0.748 | 1.048 / 1.043 | 0.982 | Additional, single; ⊃ K2369 |
| PTMUL | 914 | Dual-view | 0.591 [0.540, 0.638] | 0.570 [0.518, 0.618] | −0.021 [−0.031, −0.011] | <10^-4 | 0.001 | 0.598 / 0.585 | 1.889 / 1.944 | 0.982 | Main-text, multi; ⊃ PTMUL-D |
| PTMUL-D | 536 | Dual-view | 0.596 [0.532, 0.653] | 0.556 [0.490, 0.616] | −0.040 [−0.058, −0.022] | <10^-4 | 0.001 | 0.549 / 0.516 | 1.882 / 1.945 | 0.972 | Additional, multi; ⊂ PTMUL |
| Q3421 | 3,421 | WT-view | 0.618 [0.592, 0.643] | 0.612 [0.586, 0.638] | −0.005 [−0.012, +0.001] | 0.096 | 1.000 | 0.542 / 0.536 | 1.662 / 1.680 | 0.980 | Main-text, single; 98% in S8754 |
| S461 | 461 | WT-view | 0.768 [0.717, 0.812] | 0.773 [0.721, 0.816] | +0.004 [−0.017, +0.024] | 0.656 | 1.000 | 0.767 / 0.765 | 0.839 / 0.816 | 0.963 | Main-text, single; ⊂ S669 |
| S571 | 571 | WT-view | 0.415 [0.337, 0.490] | 0.417 [0.339, 0.492] | +0.002 [−0.016, +0.020] | 0.792 | 1.000 | 0.325 / 0.329 | 9.030 / 8.975°C | 0.969 | Additional, single; ΔTm (°C) |
| S669 | 669 | WT-view | 0.536 [0.468, 0.598] | 0.533 [0.466, 0.596] | −0.003 [−0.021, +0.014] | 0.742 | 1.000 | 0.489 / 0.489 | 1.444 / 1.463 | 0.967 | Additional, single; ⊃ S461 |
| S783 | 783 | WT-view | 0.707 [0.662, 0.748] | 0.701 [0.654, 0.743] | −0.006 [−0.015, +0.001] | 0.108 | 1.000 | 0.733 / 0.735 | 1.376 / 1.355 | 0.989 | Main-text, single; 90% in S8754 |
| S2648 | 2,648 | WT-view | 0.664 [0.638, 0.690] | 0.659 [0.631, 0.686] | −0.006 [−0.013, +0.002] | 0.140 | 1.000 | 0.634 / 0.625 | 1.147 / 1.184 | 0.979 | Main-text, single; ⊂ S8754 |
| S8754 | 8,754 | WT-view | 0.617 [0.601, 0.633] | 0.617 [0.600, 0.633] | −0.001 [−0.004, +0.003] | 0.716 | 1.000 | 0.599 / 0.596 | 1.593 / 1.607 | 0.984 | Main-text, single; ⊃ S2648, Ssym-dir |
| Ssym | 684 | WT-view | 0.778 [0.737, 0.815] | 0.754 [0.707, 0.796] | −0.024 [−0.039, −0.011] | 0.0002 | 0.002 | 0.790 / 0.772 | 1.156 / 1.194 | 0.980 | Main-text, single; 342 dir + 342 rev |
| **Mean (10 single-mutant sets)** | 24,182 | WT-view | 0.654 [0.640, 0.668] | 0.652 [0.638, 0.666] | −0.002 [−0.006, +0.002] | 0.295 | — | 0.638 / 0.635 | 1.259 / 1.270 | 0.978 | Unweighted macro-mean (RMSE excl. S571) |
| **Mean (8 main-text sets)** | 20,034 | Deployed | 0.683 [0.669, 0.695] | 0.676 [0.662, 0.689] | −0.006 [−0.011, −0.002] | 0.001 | — | 0.677 / 0.671 | 1.340 / 1.358 | 0.980 | Fig. 3a cohort (excl. S571, S669, K3822, PTMUL-D) |
| **Mean (2 multi-mutant sets)** | 1,450 | Dual-view | 0.594 [0.553, 0.631] | 0.563 [0.521, 0.602] | −0.030 [−0.041, −0.020] | <10^-4 | — | 0.574 / 0.550 | 1.886 / 1.945 | 0.977 | PTMUL & PTMUL-D |
| **Mean (all 12 sets)** | 25,632 | Deployed | 0.644 [0.631, 0.657] | 0.637 [0.623, 0.651] | −0.007 [−0.011, −0.003] | <10^-4 | — | 0.627 / 0.621 | 1.373 / 1.392 | 0.978 | All 12 external benchmarks (RMSE excl. S571) |
