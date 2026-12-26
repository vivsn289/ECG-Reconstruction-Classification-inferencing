| Run | Best ep. | Macro AUROC | AUROC NORM | AUROC MI | AUROC STTC | AUROC CD | AUROC HYP | Macro F1@0.5 | F1 NORM | F1 MI | F1 STTC | F1 CD | F1 HYP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce_full_seed42 | 21 | 0.927 | 0.946 | 0.922 | 0.928 | 0.928 | 0.909 | 0.726 | 0.855 | 0.711 | 0.747 | 0.723 | 0.593 |
| bce_full_seed43 | 14 | 0.923 | 0.940 | 0.919 | 0.928 | 0.924 | 0.907 | 0.723 | 0.851 | 0.732 | 0.713 | 0.745 | 0.573 |
| bce_full_seed44 | 20 | 0.925 | 0.946 | 0.927 | 0.929 | 0.925 | 0.897 | 0.734 | 0.851 | 0.749 | 0.729 | 0.739 | 0.600 |
| **mean ± std (n=3)** | – | **0.925 ± 0.002** | **0.944 ± 0.004** | **0.922 ± 0.004** | **0.928 ± 0.001** | **0.925 ± 0.002** | **0.904 ± 0.006** | **0.727 ± 0.006** | **0.852 ± 0.002** | **0.731 ± 0.019** | **0.729 ± 0.017** | **0.735 ± 0.011** | **0.588 ± 0.014** |
| *Strodthoff et al. 2021: best single model (resnet1d_wang)* (their test fold, not fold 9) | – | 0.930 (±0.006) | – | – | – | – | – | – | – | – | – | – | – |
| *Strodthoff et al. 2021: xresnet1d101* (their test fold, not fold 9) | – | 0.928 (±0.006) | – | – | – | – | – | – | – | – | – | – | – |
| *Strodthoff et al. 2021: ensemble* (their test fold, not fold 9) | – | 0.934 (±0.005) | – | – | – | – | – | – | – | – | – | – | – |

Fold 9 (validation), record level, n = 2146 records. Sample std (ddof=1) across seeds. F1 at a single 0.5 threshold for every class. Reference rows: Strodthoff et al. (2021), IEEE JBHI, Table II, super-diag. macro AUC on their PTB-XL test split; not directly comparable to fold-9 numbers, and they report no F1 at 0.5.
