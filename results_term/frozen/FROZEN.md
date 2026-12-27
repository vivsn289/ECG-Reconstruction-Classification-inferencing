# FROZEN: inputs of the single fold-10 evaluation

Frozen 2026-12-27T06:19:08 at commit `bcfd89f9bc41c0efd1286eeb8255cad954f080b9` (clean tree, branch term-project).

**Nothing listed here may be changed after the fold-10 evaluation.** `scripts/evaluate_classifier.py --fold 10` refuses any checkpoint/calibration pair whose SHA-256 is not in `frozen.json` next to this file.

Everything below was chosen on PTB-XL strat_fold 9 only (training on folds 1-8): the best epoch (val macro-AUROC), the carried-forward seed, the calibration method (5-fold CV inside fold 9), its parameters, and the per-class thresholds (max fold-9 F1 of calibrated probabilities).

## bce_full_seed42  (primary: MODEL_CHECKPOINT default)

- checkpoint: `checkpoints/term/bce_full_seed42/best.pt` (not in git; retrain with `python -m src_ecg_1d.train_1d --run-name bce_full_seed42 --seed 42`)
- checkpoint SHA-256: `974b2904ac9848111a5b6973474516c4846bb8d00fce86a6c7a2dfbb707372ad`
- calibration: `checkpoints/term/bce_full_seed42/calibration.json`, SHA-256 `1b3c7d68fc8163d0884d0e956105963aa0b9fd887657715bda9939904592bb42`, fitted at commit `5ae183f68d3b623ee21e7264868465f0de1faac4`
- method: **platt**, p_c = sigmoid(a_c * z_c + b_c)

| Class | a_c | b_c | threshold (calibrated prob) |
|---|---|---|---|
| NORM | 0.809291 | -0.548667 | 0.437729 |
| MI | 0.787593 | -1.233660 | 0.330041 |
| STTC | 0.798147 | -0.732951 | 0.338865 |
| CD | 0.796872 | -1.488392 | 0.440062 |
| HYP | 0.748195 | -1.433820 | 0.300596 |

<details><summary>calibration.json contents</summary>

```json
{
  "method": "platt",
  "params": {
    "a": [
      0.809290589689144,
      0.7875929790538149,
      0.7981472095553185,
      0.7968723804758678,
      0.7481946243210376
    ],
    "b": [
      -0.5486665756062828,
      -1.2336598354796,
      -0.7329514097562428,
      -1.4883916782570497,
      -1.4338200458887997
    ]
  },
  "thresholds": {
    "NORM": 0.43772868021987354,
    "MI": 0.33004072036462573,
    "STTC": 0.338865446312908,
    "CD": 0.4400620229006096,
    "HYP": 0.300596015769764
  },
  "class_names": [
    "NORM",
    "MI",
    "STTC",
    "CD",
    "HYP"
  ],
  "fit_fold": 9,
  "fit_on": "record-level fold-9 logits (window logits; 1 window per record) from evaluate_classifier",
  "n_records": 2146,
  "threshold_rule": "per class, maximise fold-9 F1 of calibrated probability >= t; t = midpoint between the chosen fold-9 score and the next lower one",
  "fold9_best_f1": {
    "NORM": 0.8591478696741854,
    "MI": 0.7386172006745363,
    "STTC": 0.7497835497835498,
    "CD": 0.7568710359408034,
    "HYP": 0.6279863481228669
  },
  "selection": {
    "rule": "simplest method not clearly beaten on 5-fold CV held-out macro NLL (better in >= 4/5 folds and mean improvement > 2 SE)",
    "rule_selected": "platt",
    "used": "platt",
    "forced": false,
    "steps": [
      {
        "current": "none",
        "candidate": "temperature",
        "mean_nll_improvement": 0.008708388660650868,
        "se": 0.0010590662961833125,
        "folds_better": 5,
        "clearly_better": true
      },
      {
        "current": "temperature",
        "candidate": "class_temperature",
        "mean_nll_improvement": 0.00022574143932851953,
        "se": 0.00018924441704390742,
        "folds_better": 4,
        "clearly_better": false
      },
      {
        "current": "temperature",
        "candidate": "platt",
        "mean_nll_improvement": 0.05803712416200953,
        "se": 0.0026470703896032126,
        "folds_better": 5,
        "clearly_better": true
      }
    ]
  },
  "checkpoint": "checkpoints/term/bce_full_seed42/best.pt",
  "checkpoint_sha256": "974b2904ac9848111a5b6973474516c4846bb8d00fce86a6c7a2dfbb707372ad",
  "eval_npz": "results_term/eval/bce_full_seed42_fold9.npz",
  "eval_npz_sha256": "d7cb6993d3b27b327128e27f9ffc195f4a3ecaba42271d15d4e292c261f7340c",
  "git": {
    "commit": "5ae183f68d3b623ee21e7264868465f0de1faac4",
    "branch": "term-project",
    "dirty": false,
    "dirty_paths": [],
    "uncommitted_results": [
      "results_term/eval/bce_full_seed42_fold9_metrics.json",
      "results_term/eval/bce_full_seed43_fold9_metrics.json",
      "results_term/eval/bce_full_seed44_fold9_metrics.json"
    ]
  },
  "created": "2026-12-27T06:14:42",
  "seed": 0,
  "note": "Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or the best achievable per-class F1; they change what the probabilities mean and where the decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up)."
}
```

</details>

## bce_full_seed43

- checkpoint: `checkpoints/term/bce_full_seed43/best.pt` (not in git; retrain with `python -m src_ecg_1d.train_1d --run-name bce_full_seed43 --seed 43`)
- checkpoint SHA-256: `22204b20b02a838c2ba41b0a0e69672e259d7ada6c96847b16a974e3b56910eb`
- calibration: `checkpoints/term/bce_full_seed43/calibration.json`, SHA-256 `902ffc045b79f22fb23ca2c8f0b44305e4c313c01104fc1a9b010eaa650d34a3`, fitted at commit `5ae183f68d3b623ee21e7264868465f0de1faac4`
- method: **platt**, p_c = sigmoid(a_c * z_c + b_c)

| Class | a_c | b_c | threshold (calibrated prob) |
|---|---|---|---|
| NORM | 0.828120 | -0.394438 | 0.431199 |
| MI | 0.810571 | -0.866326 | 0.409167 |
| STTC | 0.937409 | -1.565285 | 0.400834 |
| CD | 0.964122 | -1.192204 | 0.462996 |
| HYP | 0.812327 | -1.752735 | 0.325172 |

<details><summary>calibration.json contents</summary>

```json
{
  "method": "platt",
  "params": {
    "a": [
      0.8281198108959452,
      0.810571456189539,
      0.9374088165179363,
      0.9641219968400775,
      0.812326870319711
    ],
    "b": [
      -0.39443792417696283,
      -0.8663259751152321,
      -1.5652848387842215,
      -1.19220429913407,
      -1.75273513610508
    ]
  },
  "thresholds": {
    "NORM": 0.43119868982905407,
    "MI": 0.40916735283426,
    "STTC": 0.4008343015839665,
    "CD": 0.46299611757975634,
    "HYP": 0.3251723923219897
  },
  "class_names": [
    "NORM",
    "MI",
    "STTC",
    "CD",
    "HYP"
  ],
  "fit_fold": 9,
  "fit_on": "record-level fold-9 logits (window logits; 1 window per record) from evaluate_classifier",
  "n_records": 2146,
  "threshold_rule": "per class, maximise fold-9 F1 of calibrated probability >= t; t = midpoint between the chosen fold-9 score and the next lower one",
  "fold9_best_f1": {
    "NORM": 0.8554216867469879,
    "MI": 0.7428571428571429,
    "STTC": 0.7601078167115903,
    "CD": 0.762214983713355,
    "HYP": 0.6043956043956044
  },
  "selection": {
    "rule": "simplest method not clearly beaten on 5-fold CV held-out macro NLL (better in >= 4/5 folds and mean improvement > 2 SE)",
    "rule_selected": "platt",
    "used": "platt",
    "forced": true,
    "steps": [
      {
        "current": "none",
        "candidate": "temperature",
        "mean_nll_improvement": 0.0035767263012403848,
        "se": 0.0006456710571014558,
        "folds_better": 5,
        "clearly_better": true
      },
      {
        "current": "temperature",
        "candidate": "class_temperature",
        "mean_nll_improvement": 0.001892417402420954,
        "se": 0.00034071425870276455,
        "folds_better": 5,
        "clearly_better": true
      },
      {
        "current": "class_temperature",
        "candidate": "platt",
        "mean_nll_improvement": 0.06882974151354701,
        "se": 0.0025425027570325984,
        "folds_better": 5,
        "clearly_better": true
      }
    ]
  },
  "checkpoint": "checkpoints/term/bce_full_seed43/best.pt",
  "checkpoint_sha256": "22204b20b02a838c2ba41b0a0e69672e259d7ada6c96847b16a974e3b56910eb",
  "eval_npz": "results_term/eval/bce_full_seed43_fold9.npz",
  "eval_npz_sha256": "929ed4af389604253b28f73bbd304b4a27c6e9aca2d9327c12c671fb02ab2b09",
  "git": {
    "commit": "5ae183f68d3b623ee21e7264868465f0de1faac4",
    "branch": "term-project",
    "dirty": false,
    "dirty_paths": [],
    "uncommitted_results": [
      "results_term/eval/bce_full_seed42_fold9_metrics.json",
      "results_term/eval/bce_full_seed43_fold9_metrics.json",
      "results_term/eval/bce_full_seed44_fold9_metrics.json"
    ]
  },
  "created": "2026-12-27T06:14:55",
  "seed": 0,
  "note": "Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or the best achievable per-class F1; they change what the probabilities mean and where the decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up)."
}
```

</details>

## bce_full_seed44

- checkpoint: `checkpoints/term/bce_full_seed44/best.pt` (not in git; retrain with `python -m src_ecg_1d.train_1d --run-name bce_full_seed44 --seed 44`)
- checkpoint SHA-256: `db2508b95fdefba50a5a3ea7a9d1c8a9071bb1a396aaa84f1ff0511a3434f2a7`
- calibration: `checkpoints/term/bce_full_seed44/calibration.json`, SHA-256 `5e90f640cc1638eeb792c2f25dfbfac0e489db4eabff2b5bff78626637624870`, fitted at commit `5ae183f68d3b623ee21e7264868465f0de1faac4`
- method: **platt**, p_c = sigmoid(a_c * z_c + b_c)

| Class | a_c | b_c | threshold (calibrated prob) |
|---|---|---|---|
| NORM | 0.765304 | -0.407515 | 0.357412 |
| MI | 0.816123 | -0.633658 | 0.392125 |
| STTC | 0.867912 | -1.087843 | 0.391457 |
| CD | 0.809689 | -1.120326 | 0.388569 |
| HYP | 0.701455 | -1.278739 | 0.257633 |

<details><summary>calibration.json contents</summary>

```json
{
  "method": "platt",
  "params": {
    "a": [
      0.7653042850937298,
      0.8161225934845137,
      0.867911867330929,
      0.809688603656629,
      0.7014553361466062
    ],
    "b": [
      -0.4075146743981337,
      -0.6336584919010938,
      -1.0878427916710416,
      -1.1203264792205405,
      -1.2787392897786127
    ]
  },
  "thresholds": {
    "NORM": 0.35741231379545396,
    "MI": 0.3921253505762834,
    "STTC": 0.3914565370540609,
    "CD": 0.3885693862596836,
    "HYP": 0.2576334137473566
  },
  "class_names": [
    "NORM",
    "MI",
    "STTC",
    "CD",
    "HYP"
  ],
  "fit_fold": 9,
  "fit_on": "record-level fold-9 logits (window logits; 1 window per record) from evaluate_classifier",
  "n_records": 2146,
  "threshold_rule": "per class, maximise fold-9 F1 of calibrated probability >= t; t = midpoint between the chosen fold-9 score and the next lower one",
  "fold9_best_f1": {
    "NORM": 0.8568627450980392,
    "MI": 0.7529200359389039,
    "STTC": 0.7429577464788732,
    "CD": 0.7681307456588355,
    "HYP": 0.6078431372549019
  },
  "selection": {
    "rule": "simplest method not clearly beaten on 5-fold CV held-out macro NLL (better in >= 4/5 folds and mean improvement > 2 SE)",
    "rule_selected": "platt",
    "used": "platt",
    "forced": true,
    "steps": [
      {
        "current": "none",
        "candidate": "temperature",
        "mean_nll_improvement": 0.006235376186537567,
        "se": 0.0006360829805759505,
        "folds_better": 5,
        "clearly_better": true
      },
      {
        "current": "temperature",
        "candidate": "class_temperature",
        "mean_nll_improvement": 0.00047032134844983143,
        "se": 0.00029778391947119024,
        "folds_better": 4,
        "clearly_better": false
      },
      {
        "current": "temperature",
        "candidate": "platt",
        "mean_nll_improvement": 0.0392232999584173,
        "se": 0.002169023816895279,
        "folds_better": 5,
        "clearly_better": true
      }
    ]
  },
  "checkpoint": "checkpoints/term/bce_full_seed44/best.pt",
  "checkpoint_sha256": "db2508b95fdefba50a5a3ea7a9d1c8a9071bb1a396aaa84f1ff0511a3434f2a7",
  "eval_npz": "results_term/eval/bce_full_seed44_fold9.npz",
  "eval_npz_sha256": "e8f4e4a56c2cae0e2c0bf7e5db5a830f2b72b03e5542d3a24218652e40d77417",
  "git": {
    "commit": "5ae183f68d3b623ee21e7264868465f0de1faac4",
    "branch": "term-project",
    "dirty": false,
    "dirty_paths": [],
    "uncommitted_results": [
      "results_term/eval/bce_full_seed42_fold9_metrics.json",
      "results_term/eval/bce_full_seed43_fold9_metrics.json",
      "results_term/eval/bce_full_seed44_fold9_metrics.json"
    ]
  },
  "created": "2026-12-27T06:15:09",
  "seed": 0,
  "note": "Per-class calibration maps are strictly increasing, so they do not change per-class AUROC or the best achievable per-class F1; they change what the probabilities mean and where the decision threshold sits. They can change the ranking ACROSS classes (predicted/runner-up)."
}
```

</details>
