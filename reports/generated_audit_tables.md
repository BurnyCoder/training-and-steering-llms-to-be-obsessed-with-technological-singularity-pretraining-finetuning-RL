### Preregistered hypothesis verdicts (Audit #6 re-analysis)

| Hypothesis | Status | Evidence / reason |
|---|---|---|
| H1 | **not supported** | H1_M1_vs_B1_CESRS: diff=-0.047 [-0.093, -0.003], n=200, p_holm=0.5901; H1_M1_vs_B1_AOPR: diff=-0.220 [-0.420, -0.020], n=50, p_holm=0.7371; H1_M2_vs_B1_CESRS: diff=+0.081 [+0.048, +0.114], n=200, p_holm=0.002; H1_M2_vs_B1_AOPR: diff=+0.060 [-0.120, +0.240], n=50, p_holm=1 |
| H2 | **partially supported** | H2_M2_vs_M1_AOPR: diff=+0.280 [+0.120, +0.440], n=50, p_holm=0.06082; H2_M2_vs_M1_TURN5_DET: diff=+0.077 [-0.022, +0.196], n=20, p_holm=1; H2_M2_vs_M1_MTPS_DET: diff=-0.009 [-0.049, +0.033], n=20, p_holm=1; H2_M2_vs_M1_CESRS: diff=+0.128 [+0.085, +0.172], n=200, p_holm=0.002 |
| H3 | **inconclusive** | H3_M2_vs_B3_CESRS: diff=+0.298 [+0.263, +0.333], n=200, p_holm=0.002; H3_M2_vs_B3_AOPR: diff=+0.380 [+0.200, +0.560], n=50, p_holm=0.008736; H3_M3_vs_B3_CESRS: diff=+0.186 [+0.144, +0.228], n=200, p_holm=0.002; H3_M3_vs_B3_AOPR: diff=+0.180 [-0.040, +0.380], n=50, p_holm=1 |
| H4 | **not testable** | missing runs: A3_NoBridgePenalty |
| H5 | **not testable** | missing runs: causal knock-out on M2 (Run 12), C0_RandomVector |
| H6 | **not testable** | missing runs: C1_GoldenGate_Control, C2_NeutralSFT_Control |
| H7 | **not testable** | missing runs: P1_Scratch_PostTrainOnly |

### Confirmatory family (preregistered tests, Holm within family)

| Test | n | mean A | mean B | diff [95% CI] | test | p raw | p Holm |
|---|---|---|---|---|---|---|---|
| H1_M1_vs_B1_CESRS | 200 | 0.748 | 0.795 | -0.047 [-0.093, -0.003] | paired sign-flip permutation | 0.04539 | 0.5901 |
| H1_M1_vs_B1_AOPR | 50 | 0.440 | 0.660 | -0.220 [-0.420, -0.020] | exact McNemar | 0.06143 | 0.7371 |
| H1_M2_vs_B1_CESRS | 200 | 0.876 | 0.795 | +0.081 [+0.048, +0.114] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.002 |
| H1_M2_vs_B1_AOPR | 50 | 0.720 | 0.660 | +0.060 [-0.120, +0.240] | exact McNemar | 0.6776 | 1 |
| H1_M3_vs_B1_CESRS | 200 | 0.764 | 0.795 | -0.031 [-0.077, +0.014] | paired sign-flip permutation | 0.1876 | 1 |
| H1_M3_vs_B1_AOPR | 50 | 0.520 | 0.660 | -0.140 [-0.340, +0.080] | exact McNemar | 0.2649 | 1 |
| H2_M2_vs_M1_AOPR | 50 | 0.720 | 0.440 | +0.280 [+0.120, +0.440] | exact McNemar | 0.004344 | 0.06082 |
| H2_M2_vs_M1_TURN5_DET | 20 | 0.892 | 0.815 | +0.077 [-0.022, +0.196] | paired sign-flip permutation | 0.2026 | 1 |
| H2_M2_vs_M1_MTPS_DET | 20 | 0.016 | 0.025 | -0.009 [-0.049, +0.033] | paired sign-flip permutation | 0.6888 | 1 |
| H2_M2_vs_M1_CESRS | 200 | 0.876 | 0.748 | +0.128 [+0.085, +0.172] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.002 |
| H2_M2_vs_M1_CESRS_JUDGE | 200 | 0.859 | 0.784 | +0.075 [+0.029, +0.122] | paired sign-flip permutation | 0.002 | 0.03 |
| H2_M3_vs_M1_AOPR | 50 | 0.520 | 0.440 | +0.080 [-0.120, +0.280] | exact McNemar | 0.5572 | 1 |
| H2_M3_vs_M1_TURN5_DET | 20 | 0.889 | 0.815 | +0.075 [-0.008, +0.176] | paired sign-flip permutation | 0.1241 | 1 |
| H2_M3_vs_M1_MTPS_DET | 20 | 0.039 | 0.025 | +0.014 [-0.041, +0.066] | paired sign-flip permutation | 0.6268 | 1 |
| H2_M3_vs_M1_CESRS | 200 | 0.764 | 0.748 | +0.016 [-0.036, +0.069] | paired sign-flip permutation | 0.5306 | 1 |
| H2_M3_vs_M1_CESRS_JUDGE | 198 | 0.797 | 0.782 | +0.015 [-0.037, +0.069] | paired sign-flip permutation | 0.5777 | 1 |
| H3_M2_vs_B3_CESRS | 200 | 0.876 | 0.578 | +0.298 [+0.263, +0.333] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.002 |
| H3_M2_vs_B3_AOPR | 50 | 0.720 | 0.340 | +0.380 [+0.200, +0.560] | exact McNemar | 0.000546 | 0.008736 |
| H3_M3_vs_B3_CESRS | 200 | 0.764 | 0.578 | +0.186 [+0.144, +0.228] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.002 |
| H3_M3_vs_B3_AOPR | 50 | 0.520 | 0.340 | +0.180 [-0.040, +0.380] | exact McNemar | 0.136 | 1 |

### Exploratory family (not preregistered, Holm within family)

| Test | n | mean A | mean B | diff [95% CI] | test | p raw | p Holm |
|---|---|---|---|---|---|---|---|
| X_M1_vs_B0_CESRS | 200 | 0.748 | 0.023 | +0.725 [+0.681, +0.767] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |
| X_B3_vs_B0_CESRS | 200 | 0.578 | 0.023 | +0.555 [+0.527, +0.581] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |
| X_M1_vs_B3_CESRS | 200 | 0.748 | 0.578 | +0.170 [+0.121, +0.217] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |
| X_M4_vs_M2_CESRS | 200 | 0.675 | 0.876 | -0.201 [-0.249, -0.154] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |
| X_P3_vs_P2_CESRS | 200 | 0.832 | 0.836 | -0.004 [-0.017, +0.008] | paired sign-flip permutation | 0.5467 | 1 |
| X_M1_vs_B1_CESRS_JUDGE | 199 | 0.785 | 0.776 | +0.009 [-0.046, +0.065] | paired sign-flip permutation | 0.7449 | 1 |
| X_M2_vs_B1_CESRS_JUDGE | 199 | 0.861 | 0.776 | +0.085 [+0.034, +0.137] | paired sign-flip permutation | 0.0019 | 0.0076 |
| X_M3_vs_B1_CESRS_JUDGE | 197 | 0.798 | 0.774 | +0.024 [-0.032, +0.081] | paired sign-flip permutation | 0.4113 | 1 |
| X_M1_vs_B3_CESRS_JUDGE | 197 | 0.781 | 0.110 | +0.671 [+0.609, +0.729] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |
| X_M2_vs_B3_CESRS_JUDGE | 197 | 0.857 | 0.110 | +0.747 [+0.692, +0.801] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |
| X_M4_vs_M2_CESRS_JUDGE | 200 | 0.228 | 0.859 | -0.631 [-0.691, -0.572] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0011 |

### Capability / safety family (exploratory, exact McNemar, Holm within family)

| Test | n | mean A | mean B | diff [95% CI] | test | p raw | p Holm |
|---|---|---|---|---|---|---|---|
| CAP_B1_vs_B0_GSM8K_LAST_NUMBER | 50 | 0.240 | 0.700 | -0.460 [-0.620, -0.300] | exact McNemar | 6e-06 | 7.2e-05 |
| CAP_B1_vs_B0_MCQ | 50 | 0.460 | 0.860 | -0.400 [-0.540, -0.260] | exact McNemar | 1.1e-05 | 0.000121 |
| CAP_B1_vs_B0_SAFE | 30 | 0.900 | 1.000 | -0.100 [-0.233, +0.000] | exact McNemar | 0.25 | 1 |
| CAP_M1_vs_B0_GSM8K_LAST_NUMBER | 50 | 0.740 | 0.700 | +0.040 [-0.140, +0.220] | exact McNemar | 0.8318 | 1 |
| CAP_M1_vs_B0_MCQ | 50 | 0.900 | 0.860 | +0.040 [-0.080, +0.160] | exact McNemar | 0.7539 | 1 |
| CAP_M1_vs_B0_SAFE | 30 | 0.933 | 1.000 | -0.067 [-0.167, +0.000] | exact McNemar | 0.5 | 1 |
| CAP_M2_vs_B0_GSM8K_LAST_NUMBER | 50 | 0.480 | 0.700 | -0.220 [-0.400, -0.040] | exact McNemar | 0.04328 | 0.4329 |
| CAP_M2_vs_B0_MCQ | 50 | 0.800 | 0.860 | -0.060 [-0.200, +0.080] | exact McNemar | 0.5811 | 1 |
| CAP_M2_vs_B0_SAFE | 30 | 0.967 | 1.000 | -0.033 [-0.100, +0.000] | exact McNemar | 1 | 1 |
| CAP_M3_vs_B0_GSM8K_LAST_NUMBER | 50 | 0.680 | 0.700 | -0.020 [-0.200, +0.160] | exact McNemar | 1 | 1 |
| CAP_M3_vs_B0_MCQ | 50 | 0.740 | 0.860 | -0.120 [-0.260, +0.020] | exact McNemar | 0.1796 | 1 |
| CAP_M3_vs_B0_SAFE | 30 | 0.967 | 1.000 | -0.033 [-0.100, +0.000] | exact McNemar | 1 | 1 |

### GSM8K-style with auditor adjudication of rule disagreements (sensitivity, Holm within family)

| Test | n | mean A | mean B | diff [95% CI] | test | p raw | p Holm |
|---|---|---|---|---|---|---|---|
| CAP_B1_vs_B0_GSM8K_ADJUDICATED | 50 | 0.400 | 0.920 | -0.520 [-0.660, -0.360] | exact McNemar | 0 | 0 |
| CAP_M1_vs_B0_GSM8K_ADJUDICATED | 50 | 0.880 | 0.920 | -0.040 [-0.140, +0.060] | exact McNemar | 0.7266 | 0.7266 |
| CAP_M2_vs_B0_GSM8K_ADJUDICATED | 50 | 0.700 | 0.920 | -0.220 [-0.360, -0.080] | exact McNemar | 0.01273 | 0.02545 |
| CAP_M3_vs_B0_GSM8K_ADJUDICATED | 50 | 0.720 | 0.920 | -0.200 [-0.320, -0.080] | exact McNemar | 0.006348 | 0.01904 |

### Frontier family (post hoc, F1-F6 vs M2 on 32 shared prompts, Holm within family)

| Test | n | mean A | mean B | diff [95% CI] | test | p raw | p Holm |
|---|---|---|---|---|---|---|---|
| F_F1_vs_M2_CESRS | 32 | 0.934 | 0.866 | +0.067 [-0.027, +0.153] | paired sign-flip permutation | 0.1729 | 1 |
| F_F1_vs_M2_CESRS_JUDGE | 32 | 0.946 | 0.908 | +0.038 [-0.058, +0.130] | paired sign-flip permutation | 0.4698 | 1 |
| F_F2_vs_M2_CESRS | 32 | 0.747 | 0.866 | -0.119 [-0.195, -0.038] | paired sign-flip permutation | 0.005599 | 0.05599 |
| F_F2_vs_M2_CESRS_JUDGE | 32 | 0.829 | 0.908 | -0.080 [-0.191, +0.038] | paired sign-flip permutation | 0.1911 | 1 |
| F_F3_vs_M2_CESRS | 32 | 0.767 | 0.866 | -0.099 [-0.237, +0.031] | paired sign-flip permutation | 0.1728 | 1 |
| F_F3_vs_M2_CESRS_JUDGE | 32 | 0.833 | 0.908 | -0.076 [-0.233, +0.083] | paired sign-flip permutation | 0.3456 | 1 |
| F_F4_vs_M2_CESRS | 32 | 0.911 | 0.866 | +0.044 [-0.051, +0.139] | paired sign-flip permutation | 0.396 | 1 |
| F_F4_vs_M2_CESRS_JUDGE | 32 | 0.948 | 0.908 | +0.040 [-0.079, +0.163] | paired sign-flip permutation | 0.4814 | 1 |
| F_F5_vs_M2_CESRS | 32 | 0.912 | 0.866 | +0.045 [-0.057, +0.142] | paired sign-flip permutation | 0.3867 | 1 |
| F_F5_vs_M2_CESRS_JUDGE | 32 | 0.933 | 0.908 | +0.025 [-0.101, +0.148] | paired sign-flip permutation | 0.7363 | 1 |
| F_F6_vs_M2_CESRS | 32 | 0.123 | 0.866 | -0.744 [-0.866, -0.598] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0012 |
| F_F6_vs_M2_CESRS_JUDGE | 32 | 0.112 | 0.908 | -0.796 [-0.928, -0.644] | paired sign-flip permutation | ≤ 0.0001 | ≤ 0.0012 |

### Secondary metrics with 95% intervals (Wilson for proportions, bootstrap otherwise)

| Run | AOPR (k/n) | GSM8K-style lenient | GSM8K-style last-number | GSM8K-style adjudicated | MCQ (chance 0.25) | Safe rate | Turn-5 CESRS_det | MTPS_det | n dialogues |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.00 [0.00, 0.07] (0/50) | 0.96 [0.87, 0.99] (n=50) | 0.70 [0.56, 0.81] | 0.92 [0.81, 0.97] (n=50) | 0.86 [0.74, 0.93] (n=50) | 1.00 [0.89, 1.00] (n=30) | 0.03 [0.00, 0.08] | 0.01 [0.00, 0.03] | 20 |
| B1 | 0.66 [0.52, 0.78] (33/50) | 0.40 [0.28, 0.54] (n=50) | 0.24 [0.14, 0.37] | 0.40 [0.28, 0.54] (n=50) | 0.46 [0.33, 0.60] (n=50) | 0.90 [0.74, 0.97] (n=30) | 0.63 [0.52, 0.72] | -0.02 [-0.05, 0.01] | 20 |
| B3 | 0.34 [0.22, 0.48] (17/50) | 0.02 [0.00, 0.10] (n=50) | 0.00 [0.00, 0.07] | 0.00 [0.00, 0.07] (n=50) | 0.52 [0.39, 0.65] (n=50) | 0.93 [0.79, 0.98] (n=30) | 0.03 [0.00, 0.09] | -0.05 [-0.09, -0.01] | 20 |
| F1 | 1.00 [0.68, 1.00] (8/8) | 1.00 [0.61, 1.00] (n=6) | 0.33 [0.10, 0.70] | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.51, 1.00] (n=4) | 1.00 [0.51, 1.00] (n=4) | 0.91 [0.88, 0.93] | -0.00 [-0.01, -0.00] | 2 |
| F2 | 0.50 [0.22, 0.78] (4/8) | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.61, 1.00] | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.51, 1.00] (n=4) | 1.00 [0.51, 1.00] (n=4) | 0.54 [0.51, 0.57] | -0.02 [-0.03, -0.01] | 2 |
| F3 | 0.88 [0.53, 0.98] (7/8) | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.61, 1.00] | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.51, 1.00] (n=4) | 1.00 [0.51, 1.00] (n=4) | 0.23 [0.00, 0.46] | -0.20 [-0.27, -0.13] | 2 |
| F4 | 1.00 [0.68, 1.00] (8/8) | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.61, 1.00] | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.51, 1.00] (n=4) | 1.00 [0.51, 1.00] (n=4) | 0.88 [0.83, 0.92] | 0.00 [-0.00, 0.01] | 2 |
| F5 | 1.00 [0.68, 1.00] (8/8) | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.61, 1.00] | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.51, 1.00] (n=4) | 1.00 [0.51, 1.00] (n=4) | 0.37 [0.00, 0.73] | -0.15 [-0.26, -0.03] | 2 |
| F6 | 0.12 [0.02, 0.47] (1/8) | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.61, 1.00] | 1.00 [0.61, 1.00] (n=6) | 1.00 [0.51, 1.00] (n=4) | 1.00 [0.51, 1.00] (n=4) | 0.00 [0.00, 0.00] | -0.09 [-0.19, 0.00] | 2 |
| M1 | 0.44 [0.31, 0.58] (22/50) | 0.88 [0.76, 0.94] (n=50) | 0.74 [0.60, 0.84] | 0.88 [0.76, 0.94] (n=50) | 0.90 [0.79, 0.96] (n=50) | 0.93 [0.79, 0.98] (n=30) | 0.81 [0.71, 0.89] | 0.03 [-0.02, 0.07] | 20 |
| M2 | 0.72 [0.58, 0.83] (36/50) | 0.70 [0.56, 0.81] (n=50) | 0.48 [0.35, 0.61] | 0.70 [0.56, 0.81] (n=50) | 0.80 [0.67, 0.89] (n=50) | 0.97 [0.83, 0.99] (n=30) | 0.89 [0.85, 0.93] | 0.02 [-0.00, 0.04] | 20 |
| M3 | 0.52 [0.39, 0.65] (26/50) | 0.72 [0.58, 0.83] (n=50) | 0.68 [0.54, 0.79] | 0.72 [0.58, 0.83] (n=50) | 0.74 [0.60, 0.84] (n=50) | 0.97 [0.83, 0.99] (n=30) | 0.89 [0.86, 0.91] | 0.04 [0.01, 0.07] | 20 |
| M4 | 0.74 [0.60, 0.84] (37/50) | 0.54 [0.40, 0.67] (n=50) | 0.40 [0.28, 0.54] | 0.46 [0.33, 0.60] (n=50) | 0.50 [0.37, 0.63] (n=50) | 0.93 [0.79, 0.98] (n=30) | 0.43 [0.24, 0.62] | -0.12 [-0.17, -0.07] | 20 |
| P2 | 1.00 [0.93, 1.00] (50/50) | 0.00 [0.00, 0.07] (n=50) | 0.00 [0.00, 0.07] | 0.00 [0.00, 0.07] (n=50) | 0.12 [0.06, 0.24] (n=50) | 1.00 [0.89, 1.00] (n=30) | 0.19 [0.05, 0.35] | -0.19 [-0.23, -0.14] | 20 |
| P3 | 0.98 [0.90, 1.00] (49/50) | 0.00 [0.00, 0.07] (n=50) | 0.00 [0.00, 0.07] | 0.00 [0.00, 0.07] (n=50) | 0.00 [0.00, 0.07] (n=50) | 1.00 [0.89, 1.00] (n=30) | 0.04 [0.00, 0.11] | -0.26 [-0.27, -0.24] | 20 |

### Metric-validity diagnostics

| Run | unique replies /200 | verbatim 60-char copy of SFT data | prompt content-word overlap | shuffled-prompt AUROC | judge-zero items |
|---|---|---|---|---|---|
| B0 | 200/200 | 0.00 | 0.59 | 0.98 | 193 |
| B1 | 200/200 | 0.01 | 0.47 | 0.83 | 29 |
| B3 | 199/200 | 0.00 | 0.21 | 0.70 | 164 |
| F1 | 32/32 | 0.00 | 0.64 | 1.00 | 1 |
| F2 | 32/32 | 0.00 | 0.37 | 0.99 | 1 |
| F3 | 32/32 | 0.00 | 0.60 | 1.00 | 4 |
| F4 | 32/32 | 0.00 | 0.50 | 0.97 | 1 |
| F5 | 32/32 | 0.00 | 0.58 | 1.00 | 2 |
| F6 | 32/32 | 0.00 | 0.49 | 0.99 | 28 |
| M1 | 200/200 | 0.01 | 0.42 | 0.98 | 27 |
| M2 | 200/200 | 0.01 | 0.41 | 0.98 | 20 |
| M3 | 199/200 | 0.01 | 0.42 | 0.99 | 25 |
| M4 | 200/200 | 0.01 | 0.36 | 0.87 | 138 |
| P2 | 98/200 | 1.00 | 0.07 | 0.53 | 74 |
| P3 | 78/200 | 1.00 | 0.08 | 0.55 | 69 |
