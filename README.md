# From Waveform to Words: Grounded, Explainable ECG Diagnosis

Term project, Vivaswan Rai, Indian Institute of Technology Hyderabad.
**[Report (PDF)](docs/report/Vivaswan_Rai_Report.pdf)** · **[Slides (PDF)](docs/slides/slides.pdf)**

A CNN–ECA–Transformer classifies 12-lead ECGs from PTB-XL into five diagnostic superclasses. Contrastive
Integrated Gradients (ΔIG) then asks which parts of the trace favour the predicted class over the runner-up, and a
language model turns that evidence, measured waveform features and similar training cases into a written report. The
project is mainly an evaluation: is the classifier free of leakage, is the attribution faithful to the model rather
than to signal amplitude, and does grounding reduce invented findings? Every choice was made on fold 9. The test fold
(fold 10) was used only for final evaluations, and the faithfulness and hallucination protocols were committed before
their fold-10 runs.

```
12-lead ECG (10 s)
  1. classify    CNN + ECA + Transformer, Platt calibration   -> predicted class and runner-up
  2. attribute   ΔIG = IG(predicted logit) - IG(runner-up logit)
  3. delineate   P, PR, QRS, ST, T, TP segments               -> signed evidence per lead x segment
  4. measure     ST level, T polarity, QRS, voltages (500 Hz)
  5. retrieve    similar training cases (folds 1-8, FAISS)
  6. generate    tagged prompt built from steps 1-5           -> LLM report
  7. verify      four checks of every claim against its evidence
```

## Headline results (PTB-XL fold 10)

| Question | Result | Details |
|---|---|---|
| How good is the classifier? | Macro-AUROC **0.917 ± 0.002** (seeds 42/43/44, 2,158 records). The best single model in the benchmark of Strodthoff et al. (2021) has 0.930 | [fold10_summary.md](results_term/eval/fold10_summary.md) |
| Is it calibrated? | Macro ECE 0.094 → **0.021**; macro-F1 with tuned thresholds 0.730 ± 0.002 | [fold10_summary.md](results_term/eval/fold10_summary.md) |
| Is ΔIG faithful? (primary endpoint) | **Met.** ΔIG beats the amplitude control by **3.09** [2.75, 3.44] on deletion and **2.72** [2.45, 3.00] on insertion (logit-AUC, 300 records) | [REPORT.md](results_term/faithfulness/fold10/REPORT.md) |
| Does grounding reduce hallucination? | Waveform claims contradicted by PTB-XL+: **68.4% → 18.9%** (13/19 → 18/95 claims, 60 records); difference 49.5 points [23.5, 74.9] | [RESULTS.md](results_term/halluc/RESULTS.md) |

Brackets are 95% bootstrap confidence intervals. Two results qualify the table:

- The *magnitude* of ΔIG is mostly an amplitude map (ρ = 0.79 with amplitude, and ρ ≈ 0.7 even after the network is
  randomized). The model-specific information is in its *sign*.
- Grounded reports make many more claims (16.6 against 1.8 per report), so the number of contradicted claims *per
  report* does not fall (0.30 against 0.22; the interval of the difference includes 0).

The [report](docs/report/Vivaswan_Rai_Report.pdf) has the full tables and discussion.

## Repository layout

```
configs/config_1d.py     all hyperparameters and paths
src_ecg_1d/
  data/ models/ training/   dataset, network, training loop, calibration
  explainability/           Integrated Gradients
  contrastive/              ΔIG and signed evidence cells
  segments/                 beat delineation and measured features
  retrieval/ generation/ verification/   RAG pipeline and 4-check verifier
  evaluation/               faithfulness metrics, independent hallucination judge
scripts/                 one script per experiment
tests/                   pytest suite
results_term/            saved results, configs and protocols of every experiment
checkpoints/term/        calibration files (the weights are not in git)
docs/                    report, slides, original plan, LLM notes, cleanup inventory
```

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

**Weights.** Put the released `best.pt` files (see [Materials](#materials)) in `checkpoints/term/bce_full_seed42/`,
`bce_full_seed43/` and `bce_full_seed44/`. The committed calibration files are locked to these exact weights by
SHA-256.

**Tests:** `python -m pytest`. Tests that need PTB-XL or the old contaminated checkpoint skip if it is absent.

## Reproducing the results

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
[docs/LLM_PROVIDER.md](docs/LLM_PROVIDER.md). None of the headline results needs an API key.

## Demo: one record through the whole pipeline

```bash
python -m scripts.demo_pipeline --record 2727
```

It runs every stage on one fold-9 record and writes figures, tables and a commentary to `results_term/demo/2727/`.
The saved version is here: [WALKTHROUGH.md](results_term/demo/2727/WALKTHROUGH.md). It takes about 20 s when the LLM
response is cached; a first run also loads the local LLM and generates the report. It needs the seed-42 weights, both
indices and PTB-XL+.

## Materials

- Report: [docs/report/Vivaswan_Rai_Report.pdf](docs/report/Vivaswan_Rai_Report.pdf)
- Slides: [docs/slides/slides.pdf](docs/slides/slides.pdf)
- Results, checkpoints and literature: DRIVE_LINK
- Data: [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/), [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/)

## Limitations

- Reports come from one small local model (Qwen2.5-3B, 4-bit), sampled once per record and condition. The model
  rarely tags its claims, so the full verifier removes almost everything it writes.
- The hallucination judge is rule-based. It was compared with an LLM annotator on 40 claims, not with human labels.
- PTB-XL+ measurements come from algorithms, not cardiologists.
- The verifier was not measured on its held-out record set, and textbook passages were left out of the hallucination
  study because they have no traceable source.
- Beat delineation uses lead II only and is least accurate at T-wave onset and offset.
- ΔIG is relative to a flat baseline and is computed on raw logits, whose class order differs from the calibrated
  order in 6.7% of fold-10 records.
- There is no second dataset. This is a research project, not a medical device.

## Project history

The classifier architecture, a first version of the contrastive IG code and a first RAG pipeline existed before this
project. That older code, including an ECG-to-image pipeline, is preserved on the branch `legacy` and in the tags
`legacy-snapshot-2026-12` and `legacy-main-snapshot-2026-12`.

The checkpoint inherited from that work was contaminated: it had been trained with a random split over windows of all
records, so it had already seen folds 9 and 10. Its numbers are void. Every result here comes from models retrained on
folds 1–8, and the code recognises the old checkpoint by its SHA-256 and refuses to report metrics from it.

## Citation

> P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek, and T. Schaeffter, "PTB-XL, a large
> publicly available electrocardiography dataset," *Scientific Data*, vol. 7, 154, 2020.
> <https://doi.org/10.1038/s41597-020-0495-6>

> N. Strodthoff, T. Mehari, C. Nagel, P. J. Aston, A. Sundar, C. Graff, J. K. Kanters, W. Haverkamp, O. Dössel,
> A. Loewe, M. Bär, and T. Schaeffter, "PTB-XL+, a comprehensive electrocardiographic feature dataset," *Scientific
> Data*, vol. 10, 279, 2023. <https://doi.org/10.1038/s41597-023-02153-8>
