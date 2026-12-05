# Experimental results

## Research history
- V2: 8 variants, 208 LOSO folds, 1,968 predictions. Original fuzzy UF1 15.18%; linear UF1 26.92%. Numerical audit checked 11 source files and recomputed metrics. Two optional Groq reviews were generated and manually checked; LLM opinions are not experimental evidence.
- V3-A: 8 exploratory variants, 208 locally tested folds. Weighted fuzzy UF1 19.79%; zero-recall classes removed. Improvement not statistically established.
- PAR single seed: 14 variants, 364 folds, 3,444 predictions. Full AU FOL WCE UF1 27.41%.
- PAR five seeds: 14 variants × 5 seeds × 26 subjects = 1,820 folds; 17,220 predictions; 88.3 min reported. No reused folds; exact reason not established.

## Five-seed results
| Model | Accuracy (%) | UAR (%) | UF1 ± SD (%) |
|---|---:|---:|---:|
| Blend_AU_FOL_WCE | 33.01 | 28.10 | 27.24 ± 1.26 |
| Blend_Random_FOL_WCE | 33.17 | 27.94 | 27.14 ± 1.20 |
| Blend_AU_WCE | 34.47 | 27.36 | 27.01 ± 1.21 |
| MLP_WCE | 31.54 | 27.20 | 26.76 ± 1.41 |
| FML_Direct_WCE | 33.98 | 26.09 | 26.06 ± 0.91 |
| Linear_WCE | 29.92 | 26.00 | 25.24 ± 2.17 |
| MLP | 37.48 | 23.24 | 20.76 ± 0.86 |
| Linear | 36.10 | 21.88 | 19.21 ± 1.19 |
| FML_Direct | 39.76 | 21.70 | 17.53 ± 1.20 |
| Blend_Random | 39.92 | 21.23 | 16.09 ± 0.63 |
| Blend_AU_FOL | 40.08 | 21.27 | 16.01 ± 0.52 |
| Blend_AU | 40.24 | 21.25 | 15.78 ± 0.63 |
| FRLM_Random | 38.46 | 19.30 | 11.93 ± 0.68 |
| FRLM_AU | 39.84 | 19.80 | 11.40 ± 0.00 |

UF1 = macro F1, UAR = macro recall; SD reflects variation across optimization seeds, not independent participants. CSV metrics are fractions.

![UF1 comparison](../results/PAR_five_seed/uf1_comparison.svg)

## Prior independent paired participant bootstrap (10,000 resamples)
| Full AU FOL WCE compared with | Mean UF1 difference (pp) | 95% CI (pp) |
|---|---:|---:|
| Linear WCE | +2.01 | -2.39 to +4.67 |
| MLP WCE | +0.48 | -4.23 to +3.24 |
| Random FOL WCE | +0.10 | -0.63 to +0.67 |
| AU WCE without FOL | +0.24 | -1.91 to +1.42 |
| FML Direct WCE | +1.18 | -1.28 to +3.18 |
| AU FOL without weighting | +11.23 | -0.47 to +18.20 |

All intervals cross zero. Exploratory, unadjusted intervals are conditional on the five trained seeds. Original per-seed paired intervals are included in the aggregate CSV. Participant-level records used for this prior analysis remain private.

Rule-only AU classification nearly always predicts Others. Class balancing removes zero-recall classes for the full model; an independent contribution from AU guidance and FOL remains unproven. The reference paper's cross-dataset three-class results cannot be directly ranked against five-class LOSO.
