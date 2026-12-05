# FuzzyMENet: Neuro-Fuzzy Facial Micro-Expression Recognition

Research archive for the professor-architecture reconstruction (PAR). Work in progress; not a final publication or exact reproduction of the original professor notebook.

## Latest benchmark

CASME II: 246 audited clips, 26 subjects, five classes. Frozen Kinetics-400 R3D-18 features (512 dimensions), subject-independent leave-one-subject-out (LOSO), 14 models, five seeds (42–46), 1,820 folds, 17,220 out-of-fold predictions. These are repeated predictions, not independent participants.

| Model | Mean accuracy (%) | Mean UAR (%) | Mean UF1 ± SD (%) |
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

![UF1 comparison](results/PAR_five_seed/uf1_comparison.svg)

The full AU-guided blended model has the highest mean UF1; matched comparisons do not establish statistical superiority or the independent benefit of AU initialization.

## Repository structure

| Directory | Contents |
|---|---|
| src/ | Master engine, protected V2, V3-A, audit v1.3 |
| notebooks/ | Single-cell executable notebooks generated from sanitized source |
| results/ | V2, V3-A and five-seed PAR aggregate tables |
| docs/ | Setup, experiment report, architecture alignment, next steps |
| archive/ | Historical code revisions |

Read the [results report](docs/RESULTS.md), [architecture review](docs/METHOD_AND_LIMITATIONS.md), and [setup instructions](docs/SETUP.md).

## Reproduction

Use the [master notebook](notebooks/FuzzyMENet_PAR_Master.ipynb) on Kaggle or Colab. Private Drive identifiers and owner email have been replaced with placeholders; restore your authorized values in a private copy. The public code cannot access the original data without these values and the correct credentials. The default seed is 42; set seeds to 42–46 for the full benchmark. External Groq review and raw cloud processing are disabled by default.

No licensed facial videos, participant-level predictions, derived biometric features, private checkpoints, unpublished professor documents or credentials are included. Do not redistribute restricted data. No public code license is asserted until release terms are agreed by the research team.

Reference: X. Fan et al., *Exploring Spontaneous Facial Micro-Expressions in On-Road Driver Behavior*, IEEE Transactions on Affective Computing, 2026. [DOI](https://doi.org/10.1109/TAFFC.2026.3672547). The reference uses CASME II for training and RDFME/SDFME for three-class testing; these scores cannot be compared directly with our five-class LOSO results.
