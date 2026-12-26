# CLAUDE.md — ECG term project

CNN–ECA–Transformer classifier on PTB-XL (`src_ecg_1d/`), contrastive Integrated
Gradients (ΔIG, `src_ecg_1d/contrastive/`), and an attribution-grounded RAG
pipeline with a 4-check verifier (`retrieval/`, `generation/`, `verification/`).
The term work is evaluation and extensions, not new architecture. The work plan
is `docs/TERM_PROJECT_PLAN.md`; read it before starting a task.

## Standing rules

1. **Fold discipline (PTB-XL `strat_fold`).**
   - Train on folds 1–8 only.
   - Tune ANYTHING (thresholds, temperature, hyperparameters, k values, judge
     prompts, judge rules) on fold 9 only.
   - Fold 10 is touched only by final evaluation scripts, and only when the
     fold is passed explicitly (e.g. `--fold 10`). Never default to fold 10.
   - The case index is built from folds 1–8 only.
2. **Experiment scripts.** Every experiment script takes `--seed`, writes its
   outputs under `results_term/<experiment_name>/`, and saves its config and
   the git commit hash (`git rev-parse HEAD`, plus a dirty-tree flag) next to
   its results.
3. **Long jobs.** If a run will take longer than ~10 minutes, write the script
   and give the user the command; do not block on it.
4. **Checkpoints.** Never overwrite `checkpoints/best_model.pt`. New
   checkpoints go in `checkpoints/term/`.
5. **Git hygiene.** Do not commit `data/`, built indices (`*.faiss`, index
   metadata), or large checkpoints. Commit on branch `term-project`.
6. **Explain decisions.** After every task, explain the key design decisions
   in plain language so the user can defend them in a viva.

## Known caveats (as of 2026-12-26)

- `checkpoints/best_model.pt` comes from the old 50-epoch **CrossEntropy**
  run (Jan 2026; log is the root `training_metrics.csv`, best val macro-F1
  0.688 at epoch 48). That run used `random_split` over *windows* of all
  records, not `strat_fold`, so it has very likely trained on fold-9/10
  records. Do not report fold-9/10 numbers from it; it is fine for smoke
  tests only. It was also trained with softmax/CE, so sigmoid outputs from
  it are not meaningful per-class probabilities.
- `src_ecg_1d/train_1d.py` currently saves to `checkpoints/best_model.pt`.
  Redirect it to `checkpoints/term/` before any new training run (rule 4).
- `estimate_morphology_region()` in `contrastive/evidence.py` assumes 1-s
  beats starting at t=0; its P/QRS/ST/T labels are not physiological
  (fixed in Prompt 3 of the plan).
- Some modules in `scripts/` run their work at import time and overwrite
  tracked PNGs in `visuals/`. Run them only on purpose (`python -m scripts.X`).

## Environment and commands

- Virtualenv: `source .venv/bin/activate` (Python 3.12, torch 2.5.1+cu121;
  an RTX 4050 Laptop GPU with 6 GB is visible to PyTorch).
- PTB-XL v1.0.3 lives at `data/raw/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`
  (`configs/config_1d.DATA_ROOT`, relative to the repo root; run everything
  from the repo root as `python -m package.module`).
- Smoke tests (~5 s, CPU): `python -m pytest`
- Config: `configs/config_1d.py` is the single source of hyperparameters.
