# Cleanup inventory (step 1 of 2, nothing deleted)

Taken 2026-12-29 at commit `d6362b7`, tracked files only. This file is not counted. Sizes are working-tree bytes, 1 MB = 10^6 bytes.

## Summary

| Group | Files | Size |
|---|---:|---:|
| KEEP | 1009 | 26.28 MB |
| LEGACY | 43 | 19.63 MB |
| UNSURE | 7 | 7.47 MB |
| Total | 1059 | 53.39 MB |

Files per top-level folder:

| Folder | Files | Size | KEEP | LEGACY | UNSURE |
|---|---:|---:|---:|---:|---:|
| `(root)` | 9 | 34.3 kB | 6 | 3 | 0 |
| `checkpoints/` | 4 | 7.09 MB | 3 | 0 | 1 |
| `configs/` | 2 | 11.0 kB | 2 | 0 | 0 |
| `docs/` | 15 | 1.62 MB | 13 | 0 | 2 |
| `results/` | 10 | 17.68 MB | 0 | 10 | 0 |
| `results_1d/` | 2 | 1.1 kB | 0 | 2 | 0 |
| `results_term/` | 886 | 24.16 MB | 886 | 0 | 0 |
| `scripts/` | 30 | 0.32 MB | 27 | 2 | 1 |
| `src/` | 11 | 85.6 kB | 0 | 11 | 0 |
| `src_ecg_1d/` | 63 | 0.45 MB | 58 | 2 | 3 |
| `tests/` | 14 | 88.8 kB | 14 | 0 | 0 |
| `visuals/` | 13 | 1.85 MB | 0 | 13 | 0 |

## Must be handled in step 2

LEGACY items that something still points to. No Python code in KEEP imports or reads any of them; the breakage is in text.

| LEGACY item | Still referenced by |
|---|---|
| `training_metrics.csv` | `CLAUDE.md` (the log of the contaminated run), `docs/TERM_PROJECT_PLAN.md` (that run's ~0.69, no path), `README.md`, `docs/AUDIT.md`. The report describes the leakage but does not cite this file. |
| `results_1d/` | `docs/TERM_PROJECT_PLAN.md` (0.724 after 5 BCE epochs), `docs/AUDIT.md`. `configs/config_1d.py` sets `RESULTS_DIR = "results_1d"`, used only to build `VERIFICATION_OUTPUT_DIR`, which no code uses. The saved configs in `results_term/` repeat those two strings; leave them as they are. |
| `scripts/fix_train_val_split.py` | `CLAUDE.md` (caveat that it fails on import), `docs/AUDIT.md`, the root stub |
| `fix_train_val_split.py` | `docs/AUDIT.md` |
| `src/` | `README.md` (Legacy Pipeline section), `requirements.txt` (comments and last section), `docs/AUDIT.md` |
| `results/` | `.gitignore` patterns, `docs/AUDIT.md` |
| `visuals/` | `README.md` (sample outputs table) |
| `scripts/draw_architecture.py` | `README.md` (tree) |
| `src_ecg_1d/training/losses.py` | `README.md` (tree) |
| `src_ecg_1d/explainability/attention_maps.py` | comment in `attention_utils.py`, `docs/AUDIT.md` |

Preservation: tag `legacy-snapshot-2026-12` (on origin) holds every LEGACY file, but its versions of `run_explain_save.py` and `scripts/draw_architecture.py` are older than the current ones. The current versions stay in the `term-project` history. `legacy-main-snapshot-2026-12` contains none of the LEGACY paths, so it does not back them up.

README sections that are out of date: Quick Start, Project Overview (reports ~0.69 from the contaminated model), Repository Structure, Training outputs, Evaluation, Legacy Pipeline, Future Directions.

## KEEP

`results_term/` is listed per experiment folder; everything else per file.

| Path | Size | Reason |
|---|---:|---|
| `.gitattributes` | 0.0 kB | Git LFS rule for zips |
| `.gitignore` | 1.4 kB | Repo hygiene; still has patterns for `results/` and `results_pytorch/` |
| `CLAUDE.md` | 10.9 kB | Project rules; names some LEGACY paths |
| `README.md` | 10.0 kB | KEEP the file, but its content is the OLD README and needs a rewrite |
| `checkpoints/term/bce_full_seed42/calibration.json` | 3.0 kB | Frozen calibration for this seed |
| `checkpoints/term/bce_full_seed43/calibration.json` | 3.0 kB | Frozen calibration for this seed |
| `checkpoints/term/bce_full_seed44/calibration.json` | 3.0 kB | Frozen calibration for this seed |
| `configs/__init__.py` | 0.0 kB | Imported by `scripts/benchmark_training.py`, `scripts/check_llm.py` (+47 more) |
| `configs/config_1d.py` | 11.0 kB | Named in CLAUDE.md; imported by `scripts/benchmark_training.py`, `scripts/check_llm.py` (+47 more) |
| `docs/.gitignore` | 0.1 kB | Ignores LaTeX build files |
| `docs/LLM_PROVIDER.md` | 2.3 kB | Named by CLAUDE.md |
| `docs/TERM_PROJECT_PLAN.md` | 25.4 kB | Work plan, named by CLAUDE.md |
| `docs/report/IEEEtran.cls` | 0.28 MB | Needed to build the report |
| `docs/report/figures/curves.pdf` | 25.0 kB | Figure used by the report or slides |
| `docs/report/figures/ex2727.pdf` | 51.5 kB | Figure used by the report or slides |
| `docs/report/figures/make_figures.py` | 10.1 kB | Builds the report figures (entry point) |
| `docs/report/figures/pairs.pdf` | 24.0 kB | Figure used by the report or slides |
| `docs/report/figures/pipeline.pdf` | 27.5 kB | Figure used by the report or slides |
| `docs/report/main.pdf` | 0.37 MB | Report |
| `docs/report/main.tex` | 35.1 kB | Report source |
| `docs/slides/slides.pdf` | 0.38 MB | Slides |
| `docs/slides/slides.tex` | 17.2 kB | Slides source |
| `pytest.ini` | 0.1 kB | Test config |
| `requirements.txt` | 1.6 kB | Dependencies; the last section (tensorflow, keras, opencv, Pillow) is only for `src/` |
| `scripts/__init__.py` | 0.0 kB | Imported by `scripts/delineation_by_class.py`, `scripts/demo_pipeline.py` (+7 more) |
| `scripts/benchmark_training.py` | 5.3 kB | Produced `results_term/benchmark_training/run_config.json`; named in CLAUDE.md |
| `scripts/check_llm.py` | 2.9 kB | Produced `results_term/llm_check/run_config.json` |
| `scripts/choose_evidence_k.py` | 5.4 kB | Produced `results_term/evidence_k/run_config.json` |
| `scripts/choose_ig_steps.py` | 7.2 kB | Produced `results_term/ig_steps/ig_steps.json`; named in CLAUDE.md |
| `scripts/compare_case_retrieval.py` | 8.6 kB | Produced `results_term/rag_indices/retrieval_compare/run_config.json` |
| `scripts/compare_region_labels.py` | 6.9 kB | Produced `results_term/segments/region_label_change.json` |
| `scripts/delineation_by_class.py` | 12.0 kB | Produced `results_term/segments/delineation_by_class.json` |
| `scripts/delineation_reference_check.py` | 10.4 kB | Produced `results_term/segments/reference_check.json`, `results_term/segments/reference_check_fresh.json` (+1 more); imported by `scripts/delineation_by_class.py` |
| `scripts/demo_pipeline.py` | 36.6 kB | Produced `results_term/demo/2727/run_config.json`, `results_term/demo/2727/study_run/run_config.json` |
| `scripts/evaluate_classifier.py` | 17.9 kB | Produced `results_term/eval/bce_full_seed42_fold10_metrics.json`, `results_term/eval/bce_full_seed42_fold9_metrics.json` (+4 more); named in CLAUDE.md; imported by `scripts/run_faithfulness.py`, `tests/test_checkpoints.py` (+1 more) |
| `scripts/exploratory_signed_evidence.py` | 21.6 kB | Produced `results_term/faithfulness/exploratory/fold10_pairs.json`, `results_term/faithfulness/exploratory/fold9_compute.json` (+1 more) |
| `scripts/faithfulness_fold9_stats.py` | 4.7 kB | Produced `results_term/faithfulness/fold9_runner_up.json` |
| `scripts/features_validation_report.py` | 11.4 kB | Writes `results_term/features/validation.md` |
| `scripts/fit_calibration.py` | 21.9 kB | Produced `results_term/calibration/bce_full_seed42/calibration_report.json`, `results_term/calibration/bce_full_seed43/calibration_report.json` (+1 more); named in CLAUDE.md; imported by `scripts/summarize_test_eval.py` |
| `scripts/freeze_for_test.py` | 5.1 kB | Writes `results_term/frozen/` |
| `scripts/generate_confusion_matrix.py` | 5.0 kB | Named in CLAUDE.md; imported by `tests/test_checkpoints.py` |
| `scripts/posthoc_demo_checks.py` | 10.3 kB | Produced `results_term/posthoc_demo/run_config.json` |
| `scripts/run_delineation.py` | 11.3 kB | Produced `results_term/segments/delineation_quality.json`; imported by `scripts/demo_pipeline.py` |
| `scripts/run_faithfulness.py` | 19.9 kB | Produced `results_term/faithfulness/fold10/records.json`, `results_term/faithfulness/fold9_dev/records.json`; named in CLAUDE.md; imported by `tests/test_faithfulness.py` |
| `scripts/run_halluc.py` | 16.6 kB | Produced `results_term/halluc/run_config.json`, `results_term/halluc/run_config_ABD.json` (+2 more); imported by `scripts/demo_pipeline.py` |
| `scripts/run_rag_dev.py` | 19.6 kB | Produced `results_term/rag_dev/run_config.json`, `results_term/rag_dev_v2/run_config.json` (+2 more); imported by `scripts/demo_pipeline.py`, `src_ecg_1d/verification/run_verification.py` |
| `scripts/score_halluc.py` | 19.4 kB | Writes `results_term/halluc/scores/`; imported by `scripts/demo_pipeline.py` |
| `scripts/select_rag_sets.py` | 4.1 kB | Produced `results_term/rag_dev_v3/sets_run/run_config.json` |
| `scripts/summarize_seed_runs.py` | 8.1 kB | Writes `results_term/train/bce_full_fold9_*`; imported by `scripts/summarize_test_eval.py` |
| `scripts/summarize_test_eval.py` | 8.8 kB | Writes `results_term/eval/fold10_summary.*` |
| `scripts/validate_features.py` | 13.9 kB | Produced `results_term/features/after/run_config.json`, `results_term/features/before/run_config.json` (+1 more); imported by `scripts/features_validation_report.py` |
| `src_ecg_1d/__init__.py` | 0.0 kB | Imported by `scripts/benchmark_training.py`, `scripts/check_llm.py` (+66 more) |
| `src_ecg_1d/contrastive/__init__.py` | 0.4 kB | Imported by `scripts/compare_region_labels.py`, `scripts/demo_pipeline.py` (+13 more) |
| `src_ecg_1d/contrastive/delta_ig.py` | 7.4 kB | Imported by `scripts/compare_region_labels.py`, `scripts/demo_pipeline.py` (+3 more) |
| `src_ecg_1d/contrastive/evidence.py` | 26.2 kB | Imported by `scripts/compare_region_labels.py`, `scripts/demo_pipeline.py` (+13 more) |
| `src_ecg_1d/data/__init__.py` | 0.0 kB | Imported by `scripts/benchmark_training.py`, `scripts/choose_ig_steps.py` (+19 more) |
| `src_ecg_1d/data/dataset_1d.py` | 3.7 kB | Imported by `scripts/benchmark_training.py`, `scripts/generate_confusion_matrix.py` (+2 more) |
| `src_ecg_1d/data/loaders.py` | 7.0 kB | Imported by `scripts/benchmark_training.py`, `scripts/choose_ig_steps.py` (+16 more) |
| `src_ecg_1d/data/transforms_1d.py` | 1.7 kB | Imported by `scripts/benchmark_training.py`, `src_ecg_1d/train_1d.py` |
| `src_ecg_1d/data/windowing.py` | 0.4 kB | Imported by `scripts/choose_ig_steps.py`, `scripts/demo_pipeline.py` (+3 more) |
| `src_ecg_1d/evaluation/__init__.py` | 0.0 kB | Imported by `scripts/demo_pipeline.py`, `scripts/exploratory_signed_evidence.py` (+9 more) |
| `src_ecg_1d/evaluation/faithfulness.py` | 11.1 kB | Imported by `scripts/demo_pipeline.py`, `scripts/exploratory_signed_evidence.py` (+6 more) |
| `src_ecg_1d/evaluation/faithfulness_report.py` | 29.8 kB | Imported by `scripts/run_faithfulness.py` |
| `src_ecg_1d/evaluation/hallucination.py` | 29.3 kB | Named in CLAUDE.md; imported by `scripts/demo_pipeline.py`, `scripts/run_halluc.py` (+2 more) |
| `src_ecg_1d/explainability/__init__.py` | 0.0 kB | Imported by `scripts/choose_ig_steps.py`, `scripts/demo_pipeline.py` (+5 more) |
| `src_ecg_1d/explainability/attention_utils.py` | 1.6 kB | Imported by `src_ecg_1d/contrastive/delta_ig.py` |
| `src_ecg_1d/explainability/integrated_gradients.py` | 9.3 kB | Imported by `scripts/choose_ig_steps.py`, `scripts/demo_pipeline.py` (+5 more) |
| `src_ecg_1d/explainability/visualization.py` | 1.4 kB | Imported by `src_ecg_1d/contrastive/delta_ig.py` |
| `src_ecg_1d/generation/__init__.py` | 0.7 kB | Imported by `scripts/check_llm.py`, `scripts/demo_pipeline.py` (+13 more) |
| `src_ecg_1d/generation/generator.py` | 1.9 kB | Imported by `scripts/demo_pipeline.py`, `scripts/run_halluc.py` (+3 more) |
| `src_ecg_1d/generation/llm_client.py` | 18.7 kB | Imported by `scripts/check_llm.py`, `scripts/demo_pipeline.py` (+5 more) |
| `src_ecg_1d/generation/parser.py` | 7.8 kB | Imported by `scripts/demo_pipeline.py`, `scripts/run_halluc.py` (+9 more) |
| `src_ecg_1d/generation/prompt_builder.py` | 21.6 kB | Imported by `src_ecg_1d/generation/__init__.py`, `src_ecg_1d/generation/generator.py` (+7 more) |
| `src_ecg_1d/generation/prompts/system_prompt.txt` | 1.6 kB | System prompt used by the generator |
| `src_ecg_1d/models/cnn_backbone.py` | 3.7 kB | Imported by `src_ecg_1d/models/ecg_model.py` |
| `src_ecg_1d/models/eca.py` | 2.2 kB | Imported by `src_ecg_1d/models/cnn_backbone.py` |
| `src_ecg_1d/models/ecg_model.py` | 3.5 kB | Imported by `scripts/benchmark_training.py`, `scripts/choose_ig_steps.py` (+17 more) |
| `src_ecg_1d/models/transformer.py` | 3.0 kB | Imported by `src_ecg_1d/models/ecg_model.py` |
| `src_ecg_1d/rag_pipeline.py` | 3.8 kB | Imported by `scripts/compare_case_retrieval.py`, `scripts/demo_pipeline.py` (+3 more) |
| `src_ecg_1d/retrieval/__init__.py` | 0.5 kB | Named in CLAUDE.md; imported by `scripts/compare_case_retrieval.py`, `scripts/demo_pipeline.py` (+12 more) |
| `src_ecg_1d/retrieval/build_case_index.py` | 6.8 kB | Produced `results_term/rag_dev_v2/case_index_provenance.json`, `results_term/rag_dev_v2/run_config.json` (+7 more); named in CLAUDE.md |
| `src_ecg_1d/retrieval/build_textbook_index.py` | 1.4 kB | Produced `results_term/rag_indices/textbook/run_config.json` |
| `src_ecg_1d/retrieval/case_index.py` | 4.4 kB | Imported by `scripts/compare_case_retrieval.py`, `src_ecg_1d/retrieval/__init__.py` (+2 more) |
| `src_ecg_1d/retrieval/case_text.py` | 4.2 kB | Named in CLAUDE.md; imported by `scripts/demo_pipeline.py`, `src_ecg_1d/rag_pipeline.py` (+2 more) |
| `src_ecg_1d/retrieval/embedder.py` | 2.4 kB | Imported by `scripts/compare_case_retrieval.py`, `src_ecg_1d/retrieval/__init__.py` (+6 more) |
| `src_ecg_1d/retrieval/knowledge_base/draft_passages_FOR_REVIEW.json` | 8.0 kB | Never indexed; reviewed in `results_term/knowledge_base/KB_REVIEW.md` |
| `src_ecg_1d/retrieval/knowledge_base/ecg_passages.json` | 52.0 kB | Textbook passages that get indexed |
| `src_ecg_1d/retrieval/retriever.py` | 3.4 kB | Imported by `scripts/demo_pipeline.py`, `scripts/run_halluc.py` (+4 more) |
| `src_ecg_1d/retrieval/textbook_index.py` | 3.9 kB | Imported by `src_ecg_1d/retrieval/__init__.py`, `src_ecg_1d/retrieval/build_textbook_index.py` (+1 more) |
| `src_ecg_1d/segments/__init__.py` | 0.0 kB | Imported by `scripts/compare_region_labels.py`, `scripts/delineation_by_class.py` (+18 more) |
| `src_ecg_1d/segments/delineation.py` | 19.8 kB | Named in CLAUDE.md; imported by `scripts/compare_region_labels.py`, `scripts/delineation_by_class.py` (+14 more) |
| `src_ecg_1d/segments/features.py` | 20.0 kB | Named in CLAUDE.md; imported by `scripts/demo_pipeline.py`, `scripts/features_validation_report.py` (+6 more) |
| `src_ecg_1d/train_1d.py` | 14.7 kB | Produced `results_term/train/bce_full_seed42/run_config.json`, `results_term/train/bce_full_seed43/run_config.json` (+1 more); named in CLAUDE.md; imported by `scripts/benchmark_training.py`, `scripts/generate_confusion_matrix.py` |
| `src_ecg_1d/training/__init__.py` | 0.0 kB | Imported by `scripts/benchmark_training.py`, `scripts/choose_ig_steps.py` (+22 more) |
| `src_ecg_1d/training/calibration.py` | 15.3 kB | Imported by `scripts/choose_ig_steps.py`, `scripts/compare_case_retrieval.py` (+18 more) |
| `src_ecg_1d/training/metrics.py` | 6.0 kB | Imported by `scripts/evaluate_classifier.py`, `scripts/fit_calibration.py` (+3 more) |
| `src_ecg_1d/training/trainer_1d.py` | 3.5 kB | Imported by `scripts/benchmark_training.py`, `src_ecg_1d/train_1d.py` |
| `src_ecg_1d/utils/__init__.py` | 0.0 kB | Imported by `scripts/benchmark_training.py`, `scripts/check_llm.py` (+28 more) |
| `src_ecg_1d/utils/checkpoints.py` | 5.4 kB | Imported by `scripts/choose_ig_steps.py`, `scripts/compare_case_retrieval.py` (+18 more) |
| `src_ecg_1d/utils/run_logging.py` | 3.7 kB | Imported by `scripts/benchmark_training.py`, `scripts/check_llm.py` (+25 more) |
| `src_ecg_1d/verification/__init__.py` | 1.0 kB | Imported by `scripts/demo_pipeline.py`, `scripts/run_halluc.py` (+8 more) |
| `src_ecg_1d/verification/check_attribution_crosscheck.py` | 8.3 kB | Imported by `src_ecg_1d/verification/__init__.py`, `src_ecg_1d/verification/verifier.py` (+2 more) |
| `src_ecg_1d/verification/check_semantic_consistency.py` | 14.5 kB | Imported by `src_ecg_1d/verification/__init__.py`, `src_ecg_1d/verification/verifier.py` (+2 more) |
| `src_ecg_1d/verification/check_tag_completeness.py` | 2.1 kB | Imported by `src_ecg_1d/verification/__init__.py`, `src_ecg_1d/verification/verifier.py` |
| `src_ecg_1d/verification/check_tag_validity.py` | 1.8 kB | Imported by `src_ecg_1d/verification/__init__.py`, `src_ecg_1d/verification/verifier.py` |
| `src_ecg_1d/verification/claim_semantics.py` | 19.1 kB | Imported by `src_ecg_1d/verification/__init__.py`, `src_ecg_1d/verification/check_attribution_crosscheck.py` (+3 more) |
| `src_ecg_1d/verification/report.py` | 2.8 kB | Imported by `scripts/run_halluc.py`, `scripts/run_rag_dev.py` (+6 more) |
| `src_ecg_1d/verification/run_verification.py` | 0.5 kB | Named in CLAUDE.md and the work plan; only a forwarder to `scripts.run_rag_dev`, like `run_generation.py` |
| `src_ecg_1d/verification/verifier.py` | 5.6 kB | Imported by `scripts/demo_pipeline.py`, `scripts/run_halluc.py` (+3 more) |
| `tests/__init__.py` | 0.0 kB | Test suite |
| `tests/conftest.py` | 3.1 kB | Test suite |
| `tests/test_calibration.py` | 6.3 kB | Test suite |
| `tests/test_checkpoints.py` | 5.9 kB | Test suite |
| `tests/test_evaluate_classifier.py` | 5.9 kB | Test suite |
| `tests/test_faithfulness.py` | 5.7 kB | Test suite |
| `tests/test_hallucination_judge.py` | 4.4 kB | Test suite |
| `tests/test_integrated_gradients.py` | 5.8 kB | Test suite |
| `tests/test_llm_client.py` | 3.7 kB | Test suite |
| `tests/test_metrics.py` | 5.3 kB | Test suite |
| `tests/test_rag_evidence.py` | 16.2 kB | Test suite |
| `tests/test_rag_v3.py` | 13.3 kB | Test suite |
| `tests/test_segments.py` | 9.1 kB | Test suite |
| `tests/test_smoke.py` | 4.2 kB | Test suite |
| `results_term/benchmark_training/` (2 files) | 5.0 kB | Training-cost measurement |
| `results_term/calibration/` (10 files) | 1.48 MB | Fold-9 calibration reports and reliability plots |
| `results_term/demo/` (20 files) | 0.98 MB | Record 2727 walkthrough |
| `results_term/eval/` (11 files) | 0.13 MB | Fold-9 and single fold-10 classifier evaluation |
| `results_term/evidence_k/` (3 files) | 7.2 kB | Choice of evidence k |
| `results_term/faithfulness/` (32 files) | 2.64 MB | ΔIG faithfulness: protocol, fold 9 and fold 10 |
| `results_term/features/` (10 files) | 2.72 MB | Measured-feature validation |
| `results_term/frozen/` (2 files) | 26.7 kB | Frozen checkpoints and thresholds |
| `results_term/halluc/` (438 files) | 8.53 MB | Hallucination evaluation: protocol, outputs, scores |
| `results_term/ig_steps/` (2 files) | 72.9 kB | Choice of IG steps |
| `results_term/knowledge_base/` (1 files) | 3.8 kB | Knowledge-base review |
| `results_term/llm_check/` (3 files) | 13.2 kB | LLM availability check |
| `results_term/posthoc_demo/` (3 files) | 0.14 MB | Exploratory post-hoc checks |
| `results_term/rag_dev/` (38 files) | 0.46 MB | RAG development, run 1 |
| `results_term/rag_dev_v2/` (40 files) | 0.48 MB | RAG development, run 2 |
| `results_term/rag_dev_v3/` (3 files) | 12.2 kB | Set A/B split and verifier log |
| `results_term/rag_dev_v3_devA/` (116 files) | 1.70 MB | Set A before verifier changes |
| `results_term/rag_dev_v3_devA_after/` (116 files) | 1.70 MB | Set A after verifier changes |
| `results_term/rag_indices/` (7 files) | 0.14 MB | Index provenance and retrieval comparison |
| `results_term/segments/` (14 files) | 2.52 MB | Delineation quality and reference checks |
| `results_term/train/` (15 files) | 0.41 MB | Training runs, seeds 42/43/44 |

## LEGACY

| Path | Size | Evidence |
|---|---:|---|
| `src/` (11 files) | 85.6 kB | Old ECG-to-image pipeline (TF/Keras and PyTorch). Only files inside `src/` import it; no term script, test or run config does. |
| `results/` (10 files) | 17.68 MB | Outputs of the old image pipeline (val macro-F1 0.2856, `training_summary.txt`), last touched 2026-01-08. Nothing reads them. |
| `results_1d/` (2 files) | 1.1 kB | Two 5-epoch logs from before the term project (added 2026-07-24). No code reads them. |
| `visuals/` (13 files) | 1.85 MB | Plots from before the term project, made with the old models; none is included by the report, slides or `results_term/`. Scripts that write here create the folder themselves. |
| `training_metrics.csv` | 4.9 kB | Log of the old 50-epoch CE run (contaminated window split). No code reads it. |
| `run_explain_save.py` | 4.8 kB | Old one-shot IG overlay script. Nothing imports or names it; overlaps `run_record_explainability.py`. |
| `fix_train_val_split.py` | 0.5 kB | Redirect stub to `scripts/fix_train_val_split.py`. Nothing imports it. |
| `scripts/fix_train_val_split.py` | 1.9 kB | Splits PNGs of the old image pipeline; fails on import (no `data/processed/images/`). Imported only by the root stub. |
| `scripts/draw_architecture.py` | 2.4 kB | Draws `visuals/architecture_placeholder.png`. No code imports it and only the README tree names it; the report uses `figures/pipeline.pdf`. |
| `src_ecg_1d/training/losses.py` | 2.1 kB | `FocalLoss` only; nothing imports it (training uses `BCEWithLogitsLoss`). |
| `src_ecg_1d/explainability/attention_maps.py` | 0.5 kB | Deprecated alias of `attention_utils.py`; nothing imports it. |

Files in the LEGACY folders:

- `src/`: `__init__.py` (0.1 kB), `config.py` (2.0 kB), `config_pytorch.py` (2.9 kB), `dataset_maker.py` (2.3 kB), `ecg_to_image.py` (27.8 kB), `generate_images.py` (5.7 kB), `generate_images_resume.py` (9.8 kB), `model_architecture.py` (5.1 kB), `model_architecture_pytorch.py` (4.5 kB), `train.py` (14.7 kB), `train_pytorch.py` (10.6 kB)
- `results/`: `confusion_matrix.png` (59.0 kB), `logs/per_class_metrics.csv` (3.8 kB), `logs/training_log.csv` (4.8 kB), `models/best_model.h5` (7.13 MB), `models/best_model.pt` (1.54 MB), `models/final_model.h5` (7.13 MB), `models/swa_final.pt` (1.54 MB), `per_class_accuracy.png` (0.19 MB), `training_history.png` (89.2 kB), `training_summary.txt` (1.0 kB)
- `results_1d/`: `training_metrics_bce_refactored_5ep.csv` (0.6 kB), `training_metrics_ce_baseline_5ep.csv` (0.6 kB)
- `visuals/`: `architecture_placeholder.png` (0.12 MB), `attention_viz_mi_case.png` (0.21 MB), `bce_refactor_training_curves.png` (91.7 kB), `confusion_matrix.png` (0.16 MB), `ecg_ig_overlay.png` (0.27 MB), `ig_record_1000.png` (0.14 MB), `ig_record_5020.png` (0.14 MB), `ig_record_8918.png` (0.14 MB), `ig_signal.png` (0.11 MB), `lead_attribution.png` (85.6 kB), `macro_f1_ce_vs_bce_comparison.png` (85.0 kB), `macro_f1_progress.png` (0.16 MB), `training_curves.png` (0.14 MB)

## UNSURE

| Path | Size | Why undecided |
|---|---:|---|
| `checkpoints/best_model.pt` | 7.08 MB | The contaminated legacy model. No reported number uses it, but `tests/test_checkpoints.py` loads it to prove the guard works, and config and CLAUDE.md name it. Without it those tests skip rather than fail. Decision: publish a contaminated model, or lose that test coverage? Suggest KEEP. |
| `docs/AUDIT.md` | 5.2 kB | Code audit of May 2026, before the term project. Nothing links to it, and most paths it names are LEGACY; it does record the `random_split` leakage finding. Suggest LEGACY, unless you want it as evidence for that finding. |
| `docs/report/Vivaswan_Rai_Report.pdf` | 0.37 MB | Byte-identical copy of `docs/report/main.pdf`. Is this the submission copy you want public under that name? Suggest keeping only one of the two. |
| `scripts/generate_lead_attribution.py` | 4.6 kB | Works on the 1D model, but only the old README sections (and AUDIT.md) name it; no term result comes from it. Suggest LEGACY if the README is rewritten. |
| `src_ecg_1d/explainability/run_record_explainability.py` | 6.1 kB | Same situation: imports cleanly, named only by the old README sections and AUDIT.md. Suggest LEGACY if the README is rewritten. |
| `src_ecg_1d/contrastive/run_contrastive.py` | 7.8 kB | Manual demo of ΔIG; nothing imports or names it. Superseded by `scripts/demo_pipeline.py`, but part of the ΔIG package. Suggest LEGACY. |
| `src_ecg_1d/generation/run_generation.py` | 0.5 kB | Marked DEPRECATED; only forwards to `scripts.run_rag_dev`. Nothing imports or names it. Suggest LEGACY. |

## Large files, private data, duplicates

**Tracked binaries over 5 MB**

- `checkpoints/best_model.pt`: 7.08 MB (UNSURE)
- `results/models/best_model.h5`: 7.13 MB (LEGACY)
- `results/models/final_model.h5`: 7.13 MB (LEGACY)

**Secrets and personal data**

- No API key, token or private key found in the current tracked files (pattern search; git history was not searched).
- Your name and institute email are in `docs/report/main.tex`, `docs/slides/slides.tex` and presumably the PDFs built from them. Normal for a report, but they become public.
- 56 files contain the local path `/home/vivaswan/...`, nearly all saved run configs and logs; the two demo run configs also contain `/mnt/c/Users/vivaswan/...`. Low sensitivity. Editing them would alter provenance records.
- `results_term/` holds per-record outputs for PTB-XL ECG ids (public dataset).

**Identical files**

- `docs/report/main.pdf` = `docs/report/Vivaswan_Rai_Report.pdf` (see UNSURE)
- `results_term/halluc/run_config.json` = `run_config_ABD.json`
- `results_term/faithfulness/subset_fold9.json` = `fold9_dev/subset.json`; `subset_fold10.json` = `fold10/subset.json`
- Many files in `results_term/rag_dev_v3_devA/` and `rag_dev_v3_devA_after/` (same LLM outputs, verifier rerun). All of these are run records: KEEP.
- Several empty `__init__.py` files.
- Obsolete rather than identical: `fix_train_val_split.py` (stub), `attention_maps.py` (alias), `run_generation.py` (forwarder).

## How this was checked

- Static import graph over every tracked `.py` file, starting from the tests, the demo scripts, `make_figures.py`, the scripts named in CLAUDE.md and the docs, and the producing command saved in the `results_term/` JSON files. Scripts whose outputs carry no saved command were matched by the paths they write.
- Current tree: 121 tests pass. Every module in `scripts/`, `src_ecg_1d/` and `configs/` imports, including both demo scripts, except `scripts/fix_train_val_split.py`.
- Scratch copy with all LEGACY items removed: all 121 tests pass and every remaining module imports. One test needs the copy to be a git repo, because it checks the commit hash; it failed until the copy was made one. UNSURE items were still present in this copy.
- Demo and experiment scripts were imported, not run. `make_figures.py` was only parsed.
- Existing gap, unrelated to the cleanup: `make_figures.py` says its inputs are committed, but `results_term/faithfulness/fold10/raw.npz` is git-ignored, so a fresh clone cannot rebuild all the figures. The built PDFs are tracked.
