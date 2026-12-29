# Reproducing the results

The [README](../README.md) describes the project; this file has the full setup and every command.

## Setup

Python 3.12. The results were produced on an RTX 4050 Laptop GPU (6 GB) with CUDA 12.1. Run everything from the
repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Data** (not in git):

| Dataset | Download | Put it in |
|---|---|---|
| PTB-XL 1.0.3 | <https://physionet.org/content/ptb-xl/1.0.3/> | `data/raw/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/` (must contain `ptbxl_database.csv`) |
| PTB-XL+ 1.0.1 | <https://physionet.org/content/ptb-xl-plus/1.0.1/> | `features/12sl_features.csv` and `features/unig_features.csv` in `data/raw/ptb-xl-plus/features/` |

The delineation check downloads the PTB-XL+ fiducial points it needs by itself.

**Weights.** Put the released `best.pt` files (shared folder linked in the [README](../README.md#report-slides-and-data)) in `checkpoints/term/bce_full_seed42/`,
`bce_full_seed43/` and `bce_full_seed44/`. The committed calibration files are locked to these exact weights by
SHA-256.

**Tests:** `python -m pytest`. Tests that need PTB-XL or the old contaminated checkpoint skip if it is absent.

## Experiments

The saved results in `results_term/` are the ones in the report. Reportable runs need a clean git tree. The fold-10
scripts accept only the frozen weights and never overwrite a saved result, so the commands below write fold-10
reruns to new folders. Times are from the RTX 4050; "not timed" means no runtime was recorded.

| Step | Command | Time |
|---|---|---|
| Train (repeat with 43, 44) | `python -m src_ecg_1d.train_1d --run-name bce_full_seed42 --seed 42` | about 95 s loading, then 8–10 s per epoch, 24–31 epochs |
| Evaluate on fold 9 | `python -m scripts.evaluate_classifier --checkpoint checkpoints/term/bce_full_seed42/best.pt --seed 42` | about 15 s |
| Fit calibration (fold 9) | `python -m scripts.fit_calibration --checkpoint checkpoints/term/bce_full_seed42/best.pt` (seeds 43, 44: add `--method platt`) | not timed |
| **Classifier, fold 10** (each seed) | `python -m scripts.evaluate_classifier --fold 10 --checkpoint checkpoints/term/bce_full_seed42/best.pt --calibration checkpoints/term/bce_full_seed42/calibration.json --out-dir results_term/eval_repro` | not timed |
| Choose IG steps (fold 9) | `python -m scripts.choose_ig_steps --seed 0 --n-records 50` | not timed |
| Delineate folds 1–9 | `python -m scripts.run_delineation --seed 0 --workers 4` | about 5 min |
| Check delineation | `python -m scripts.delineation_reference_check --seed 0 --n-records 300` | not timed |
| Validate features | `python -m scripts.validate_features --seed 0 --tag after` | not timed |
| **Faithfulness, fold 10** | `python -m scripts.run_faithfulness --fold 10 --n-records 300 --seed 0 --out-name fold10_repro` | about 11 min, plus bootstrap |
| Build the retrieval indices | `python -m src_ecg_1d.retrieval.build_textbook_index --seed 0`<br>`python -m src_ecg_1d.retrieval.build_case_index --seed 0` | case index: about 42 min |
| **Hallucination, fold 10** | see below | about 73 min generating |
| Report figures | `python docs/report/figures/make_figures.py` | seconds |

Retraining gives new weights with a different SHA-256. Refit the calibration before using them; the fold-10 scripts
will refuse them.

Hallucination study (needs the indices, PTB-XL+ and a CUDA GPU; downloads Qwen2.5-3B-Instruct on first use):

```bash
mkdir -p results_term/halluc_repro && cp results_term/halluc/records.json results_term/halluc_repro/
python -m scripts.run_halluc run --fold 10 --seed 0 --name halluc_repro                  # A, B, D; C and C2 follow from B (53 min)
python -m scripts.run_halluc run --fold 10 --seed 0 --name halluc_repro --conditions E   # 20 min
python -m scripts.score_halluc --name halluc_repro --seed 0
```

The figure script reads `results_term/faithfulness/fold10/raw.npz` (29 MB, not in git). It is written by the
fold-10 faithfulness run; copy it there from `fold10_repro/`.

The RAG development runs (`scripts/run_rag_dev.py`, fold 9) use the Gemini API and need `GEMINI_API_KEY`; see
[LLM_PROVIDER.md](LLM_PROVIDER.md). None of the headline results needs an API key.

## Demo: one record through the whole pipeline

```bash
python -m scripts.demo_pipeline --record 2727
```

It runs every stage on one fold-9 record and writes figures, tables and a commentary to `results_term/demo/2727/`.
The saved version is here: [WALKTHROUGH.md](../results_term/demo/2727/WALKTHROUGH.md). It takes about 20 s when the LLM
response is cached; a first run also loads the local LLM and generates the report. It needs the seed-42 weights, both
indices and PTB-XL+.
