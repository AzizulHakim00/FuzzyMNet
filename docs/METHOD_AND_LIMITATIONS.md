# Architecture alignment

| Component | PAR reconstruction | Assessment |
|---|---|---|
| R3D-18, Kinetics-400, 512 features | Cached frozen backbone | Implemented; adaptation not validated |
| FML | Five Gaussian memberships | Reconstruction differs from draft |
| FRLM | 30 rules, selected antecedent product | Modified |
| FACS AU initialization | Training-fold AU associations | Mapping differs from draft |
| Direct classifier | Membership-based direct pathway | Modified |
| Adaptive blend | Learnable sigmoid coefficient and softmax | Implemented |
| FOL | Provisional fuzzy targets, L1 penalty, WCE variant | Modified |
| LOSO | 26 subjects, five classes, repeated seeds | Completed |
| Backbone backpropagation | Optional last-block/full modes | Not validated |
| Multi-dataset testing | Portable feature adapter | Pending |

This is a diagram-guided reconstruction, not the original professor notebook. V2/V3-A used 16 projected dimensions and 12 rules as exploratory baselines. The original draft's illustrative performance values are not achieved results. Novelty, AU interpretability and cross-dataset generalization remain unvalidated.

## Next steps
1. Freeze current results and diagnose checkpoint identity differences.
2. Verify storage budget and run a small GPU smoke test; compare matched frozen and partially fine-tuned controls.
3. Test fixed versus learned blending, normalized rules and shuffled AU initialization; assess rule utilization.
4. Reconcile the exact professor FOL formulation and use subject-independent inner tuning.
5. Obtain authorized additional datasets (SAMM, SMIC-HS, CAS(ME)³, DFME, SDFME); run standard and cross-domain protocols.

No claim of state-of-the-art or publication readiness.
