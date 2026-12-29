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
4. **Checkpoints.** New checkpoints go in `checkpoints/term/`. The legacy
   `checkpoints/best_model.pt` is not in this branch: never commit it back,
   and never overwrite it if it was restored locally.
5. **Git hygiene.** Do not commit `data/`, built indices (`*.faiss`, index
   metadata), or large checkpoints. Commit on branch `term-project`.
6. **Explain decisions.** After every task, explain the key design decisions
   in plain language so the user can defend them in a viva.
7. **Clean tree for reported numbers.** Every run whose numbers will be
   reported starts from a clean working tree (no uncommitted changes to
   tracked files): commit first, then run. `train_1d.py`,
   `scripts/fit_calibration.py` and `scripts/evaluate_classifier.py` refuse a
   dirty tree unless `--allow-dirty` is passed (development only; never
   report those numbers), and fold 10 refuses `--allow-dirty` outright.

## Known caveats (as of 2026-12-26)

- `checkpoints/best_model.pt` is the LEGACY, CONTAMINATED model. It was
  removed from this branch on 2026-12-29 and is kept, with its log
  `training_metrics.csv` and the old image pipeline, in the tag
  `legacy-snapshot-2026-12`. It is the old 50-epoch CrossEntropy run (Jan 2026)
  trained with `random_split` over *windows* of all records, so it has seen
  folds 9/10. Never report a number from it. It is identified by SHA-256 in
  `configs/config_1d.py`. `src_ecg_1d/utils/checkpoints.load_model_checkpoint`
  prints a loud banner when it (or a renamed copy) is loaded, and raises
  `ContaminatedCheckpointError` instead when called with
  `refuse_contaminated=True`; every script that reports metrics does that
  unless `--allow-legacy` is passed (`scripts/evaluate_classifier.py`,
  `scripts/generate_confusion_matrix.py`, `verification/run_verification.py`).
  `save_model_checkpoint` refuses to overwrite it. Always load and save
  models through those two functions.
- Scripts pick their model from `configs.config_1d.MODEL_CHECKPOINT`, which
  defaults to `checkpoints/term/bce_full_seed42/best.pt` (the seed carried
  forward from Prompt 1; not in git, retrain with
  `python -m src_ecg_1d.train_1d --run-name bce_full_seed42 --seed 42`).
  Override with `ECG_CHECKPOINT=checkpoints/term/<run>/best.pt`.
- `train_1d.py` writes `checkpoints/term/<run_name>/{best,last}.pt` and
  `results_term/train/<run_name>/`; best checkpoint and early stopping use
  fold-9 macro-AUROC; macro/per-class F1 at 0.5 is logged alongside.
- `scripts/evaluate_classifier.py` evaluates one fold (default 9) and saves
  logits/probabilities/labels to `results_term/eval/<run>_fold<k>.npz`
  (git-ignored; rebuild in ~15 s). Fold 10 requires `--calibration`, a
  clean tree, the frozen pair from `results_term/frozen/frozen.json`, and
  refuses to overwrite an existing fold-10 result.
- Fold 10 HAS BEEN EVALUATED (2026-12-27, once, seeds 42/43/44, frozen at
  commit `06d9323`): `results_term/eval/fold10_summary.md`. From now on no
  checkpoint, calibration, threshold or classifier hyperparameter may be
  chosen with fold-10 numbers in mind; later prompts that evaluate on fold
  10 (faithfulness, hallucination) use these frozen models unchanged.
- Raw sigmoid outputs are inflated per class by `pos_weight`. Every
  downstream decision uses `checkpoints/term/<run>/calibration.json`
  (fitted on fold 9 by `scripts/fit_calibration.py`; method, per-class
  params and F1-optimal thresholds; SHA-256-locked to its `best.pt`) via
  `training/calibration.py` (`load_calibration_for_checkpoint`,
  `record_prediction`). ΔIG's predicted/runner-up pair is the top two
  CALIBRATED record probabilities, the same pair for every window.
  `PREDICTION_THRESHOLD` (0.5, raw) is only for training logs and the
  "@0.5" baseline column.
- `results_term/frozen/FROZEN.md` lists the frozen checkpoints, calibration
  and thresholds used for the single fold-10 evaluation. Nothing listed
  there may change afterwards.
- Integrated Gradients (`explainability/integrated_gradients.py`) uses the
  midpoint rule, batched, with TF32 disabled. With ReLU + LayerNorm the
  integrand is very rough near the baseline, so completeness needs many
  steps. `IG_STEPS = 256` was chosen by `scripts/choose_ig_steps.py` on
  fold 9 (bce_full_seed42: per-pass gap median 1.6%, p90 8.8%; 10% of
  passes still exceed 10%, mostly runner-up passes with a tiny logit
  change). Re-measure if the model changes.
- Evidence regions come from real delineation
  (`src_ecg_1d/segments/delineation.py`: NeuroKit2 dwt on lead II at
  100 Hz, same boundaries for all leads, rules and fallbacks in its
  docstring, quality ok/partial/failed). Pass
  `extract_evidence(..., segment_mask=evidence_mask(record))`; without a
  mask regions are "unknown". Masks are cached in
  `data/cache/segments/<method>_<fs>hz_v<VERSION>/`: bump `VERSION` when a
  rule changes. The old fixed-cycle `estimate_morphology_region()`
  (1-s beats from t=0) is deprecated, behind `use_legacy_heuristic=True`,
  for comparison only. Agreement with PTB-XL+ ECGDeli points:
  `results_term/segments/reference_check*.md`.
- Faithfulness of ΔIG HAS BEEN EVALUATED on fold 10 (2026-12-27, once,
  subset T = 300 records, protocol `results_term/faithfulness/PROTOCOL.md`
  committed at `17b6576` before the run): `results_term/faithfulness/fold10/`.
  `scripts/run_faithfulness.py --fold 10` refuses to run again (output exists).
  ΔIG beats the |x − b| amplitude control on deletion and insertion, but
  |·|-cell rankings correlate ρ ≈ 0.8 with amplitude and stay ρ ≈ 0.7 under
  full model randomization; segment enrichment is the same for all classes
  (see fold10/POSTHOC_NOTES.md). Develop further work on
  `results_term/faithfulness/fold9_dev/` only.
- Hallucination of generated reports HAS BEEN EVALUATED on fold 10
  (2026-12-28, once, 60 records, protocol `results_term/halluc/PROTOCOL_HALLUC.md`
  committed at `9b38313` before generation): `results_term/halluc/RESULTS.md`.
  Local generator `Qwen/Qwen2.5-3B-Instruct` (4-bit, `LocalHFClient`,
  `LLM_PROVIDER="local_hf"`), independent judge
  `src_ecg_1d/evaluation/hallucination.py` (never import the verifier there).
  Do not rerun it on fold 10 with changed prompts, judge or model.
- WSL's wall clock jumps (even backwards); time things with
  `time.perf_counter()`, never `time.time()`.
- Without the legacy checkpoint the tests that load it skip with the reason
  "legacy checkpoint not in this branch; see tag legacy-snapshot-2026-12".

## Environment and commands

- Virtualenv: `source .venv/bin/activate` (Python 3.12, torch 2.5.1+cu121;
  an RTX 4050 Laptop GPU with 6 GB is visible to PyTorch).
- PTB-XL v1.0.3 lives at `data/raw/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`
  (`configs/config_1d.DATA_ROOT`, relative to the repo root; run everything
  from the repo root as `python -m package.module`).
- Tests (~10 s, CPU): `python -m pytest`
- Training cost on the RTX 4050 (batch 32, 2 workers, measured): ~95 s to
  load the dataset into RAM (~2.5 GB peak), ~10 s per epoch, 118 MB GPU.
  Re-measure with `python -m scripts.benchmark_training`.
- Config: `configs/config_1d.py` is the single source of hyperparameters.
- RAG LLM (2026-12-27): `configs/config_1d.LLM_PROVIDER = "gemini"`, model
  `gemini-3.6-flash` version `3.6-flash-07-2026`, temperature 0, seed 0,
  thinking `medium`, max_output_tokens 16384; key from `GEMINI_API_KEY` only.
  Free tier: Google may use inputs (fine for PTB-XL only; `docs/LLM_PROVIDER.md`).
  Responses are cached in `data/cache/llm/` by request hash; a daily-quota
  stop exits with code 3 and a rerun resumes.
- Case indices (2026-12-28). `data/indices/case`: 17,084 cases from folds
  1–8, built at commit `52c90a8` in 2318 s (provenance:
  `results_term/rag_indices/case/run_config.json`), text v1 = class-named
  summaries; used by `results_term/rag_dev_v2/`. `data/indices/case_v2`
  (default, `configs/config_1d.CASE_INDEX_NAME`): text v2 = evidence-only
  (`src_ecg_1d/retrieval/case_text.py`: cells, net share, measured features;
  no class names, labels or prediction), 17,084 cases, built at `0597dec` in
  2491 s (`python -m src_ecg_1d.retrieval.build_case_index --seed 0`;
  provenance `results_term/rag_indices/case_v2/run_config.json`; before/after
  retrieval: `results_term/rag_indices/retrieval_compare/`). The case query
  uses the same function; the textbook query keeps `record_evidence_query`.
  `results_term/rag_dev/` used the 50-record index `data/indices/case_limit50`;
  the July legacy index is `data/indices/case_STALE_2026-07-16_legacy`. The
  embedding model revision is pinned
  (`configs/config_1d.EMBEDDING_MODEL_REVISION`); rebuild the indices if it
  changes.
- Measured features v2 (`src_ecg_1d/segments/features.py`, 2026-12-28): 500
  Hz signal, S = deepest negative QRS deflection, cut-off waves not
  measurable (None, never 0), QRS duration from the 12-lead spatial velocity
  (the lead-II delineation itself is unchanged). Validated on 300 fold-9
  records against PTB-XL+ 12SL and Uni-G:
  `results_term/features/validation.md`. `features.UNRELIABLE` (QRS
  duration, flat T, biphasic T) are always shown UNCERTAIN.
- LLM calls: every non-cached call is appended to
  `data/cache/llm/calls.jsonl` with its Pacific date (quota day);
  `llm_client.calls_on(date)` counts them. The API does not report quota,
  but its 429 does: the free tier allows 20 requests per day for
  `gemini-3.6-flash` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`),
  reset at midnight Pacific. Plan runs in batches of at most 20 new calls.
- The verifier was debugged on the 5 rag_dev outputs. rag_dev_v3 develops it on
  set A and measures it on set B (`results_term/rag_dev_v3/sets.json`, fixed
  before any LLM run): never change the verifier because of a set-B output.
  Set-A development log: `results_term/rag_dev_v3/verifier_dev_setA.md`.
