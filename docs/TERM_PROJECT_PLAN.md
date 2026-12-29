# Term Project Plan — From Waveform to Words: Grounded, Explainable ECG Diagnosis

> **Note (2026-12-29).** This is the original plan, kept as written. Its numbers (macro-F1 0.69 and 0.724)
> came from earlier models and are superseded by the final results in the report,
> [`docs/report/Vivaswan_Rai_Report.pdf`](report/Vivaswan_Rai_Report.pdf). Some paths it names
> (`results_1d/`, `checkpoints/best_model.pt`) now exist only in the tag `legacy-snapshot-2026-12`.

Put this file in the repo at `docs/TERM_PROJECT_PLAN.md`. Every prompt below tells Claude Code to read it first.

---

## 1. Where things stand (checked against GitHub, last push 24 Jul 2026)

**Already exists**
- `src_ecg_1d/models/` — 4-stage residual 1-D CNN + ECA + 2-layer pre-norm Transformer (`ECGClassifier1D`)
- `src_ecg_1d/train_1d.py`, `training/trainer_1d.py` — BCEWithLogitsLoss + `pos_weight`, `strat_fold` split (1–8 / 9 / 10)
- `src_ecg_1d/contrastive/` — ΔIG (`compute_contrastive_ig`, `compute_record_contrastive_ig`) and evidence extraction
- `src_ecg_1d/retrieval/`, `generation/`, `verification/` — FAISS textbook + case indices, prompt builder, LLM client, claim parser, 4-check verifier
- Logged results: val macro-F1 0.724 after 5 BCE epochs (`results_1d/`), ~0.69 from the older 50-epoch CE run

**Problems found in the code**
1. **The repo is not runnable from GitHub.** Every script imports `src_ecg_1d.data` (`loaders`, `dataset_1d`, `transforms_1d`, `windowing`), and that package is not in the repo. The cause is confirmed: `.gitignore` line 2 (`data/`) matches *every* folder named `data`, including `src_ecg_1d/data/`, so git silently skipped it. The fix is to change the rule to `/data/`. `src_ecg_1d.zip` is only a Git LFS pointer. The working copy on your machine is the source of truth.
2. **The P/QRS/ST/T labels are not real.** `estimate_morphology_region()` in `contrastive/evidence.py` assumes every heartbeat lasts exactly 1 s and starts at t = 0 (`_CARDIAC_CYCLE_SAMPLES = SAMPLING_RATE`). Any "ST-segment" label in evidence, prompts and verification check 3 is therefore essentially arbitrary. Real beat delineation is required.
3. A single threshold (0.5) for every class; no calibration; no AUROC; no fold-10 test results anywhere.
4. `LLM_MODEL = "claude-sonnet-4-6"` may be outdated. Confirm a working model ID before running any experiments.
5. The RAG pipeline has never been run end to end as far as the repo shows: no built indices, generated reports or verification outputs are committed.

## 2. Work list (what the term project needs)

| # | Work item | Proposal objective | Priority |
|---|---|---|---|
| 0 | Pick the right local copy, push the missing `data/` package, CLAUDE.md, smoke tests | — | Must |
| 1 | Full training runs (3 seeds) + evaluation script; fold-9 evaluation only (macro/per-class AUROC and F1) | Obj. 1 | Must |
| 2 | Per-class thresholds (fold 9) + temperature scaling + ECE, then the single fold-10 evaluation | Obj. 1 | Must |
| 3 | Real beat delineation → segment-level ΔIG (lead × segment); replace the fixed-cycle heuristic | Obj. 2 | Must |
| 4 | Faithfulness: deletion/insertion, randomization sanity check, baseline/noise robustness, clinical-signature analysis | Obj. 2 | Must |
| 5 | Run RAG end to end: build indices, fix bugs, smoke test on 5 records | Obj. 3 | Must |
| 6 | Hallucination evaluation: independent judge, unconstrained vs grounded vs +verification, ablation of each check | Obj. 3 | Must |
| 7 | Validate the judge against your own manual labels (~40 reports) | Obj. 3 | Must |
| 8 | Second dataset: loader + label-mapping proposal (stop for approval) | Stretch | Stretch |
| 9 | Forgetting experiment: fine-tune vs replay vs retrieval memory | Stretch | Stretch |
| 10 | Results consolidation: figures, tables, README, push | All | Must |

Rough effort: items 0–2 take about 1 week, 3–4 about 2 weeks, 5–7 about 2 weeks, 8–9 about 2 weeks, and 10 a few days.

## 3. How to use the prompts

1. Open Claude Code **in the repo root** of the right local copy (see section 4) and create a branch: `git checkout -b term-project`.
2. Run the prompts **in order, one per session**. Don't start the next one until the previous one's acceptance checks pass.
3. Each prompt ends with Claude Code explaining its decisions. Read that part carefully: you'll have to defend this work in the viva.
4. Long runs (training, IG over hundreds of records, LLM experiments) should go in `scripts/` with a command you start yourself. Don't let Claude Code sit waiting on a 3-hour job.

## 4. Which local repo to use

The training logs point to a Linux path (`/home/vivaswan/DL/nag_proj`), so the working copy is probably inside **WSL**, not in your Windows folders. In a WSL terminal, run:

```bash
for d in $(find ~ -maxdepth 6 -type d -name src_ecg_1d 2>/dev/null); do
  r=$(dirname "$d"); echo "== $r"
  ls "$d" | tr '\n' ' '; echo
  [ -d "$d/data" ] && echo "   has data/ package: YES" || echo "   has data/ package: NO"
  git -C "$r" remote get-url origin 2>/dev/null
  git -C "$r" log -1 --format='   last commit: %ci  %s' 2>/dev/null
  echo "   uncommitted changes: $(git -C "$r" status --short 2>/dev/null | wc -l)"
done
```

Use the copy that (a) **has `src_ecg_1d/data/`**, (b) has `contrastive/`, `retrieval/`, `generation/` and `verification/`, and (c) has PTB-XL under `data/raw/ptb-xl/...`. If several match, pick the one with the newest commit and the most uncommitted work. Your from-scratch rebuild (`src/` package with `eca.py`, `cnn_backbone.py` and so on) is a learning copy without the RAG layers, so don't use it as the base.

---

## 5. Prompts for Claude Code

### Prompt 0 — Orientation, CLAUDE.md, smoke tests

```
Read docs/TERM_PROJECT_PLAN.md fully before doing anything. This repo is my ECG term project: a CNN–ECA–Transformer classifier on PTB-XL, contrastive Integrated Gradients (ΔIG), and an attribution-grounded RAG pipeline with a 4-check verifier. The term work is mostly evaluation and extensions, not new architecture.

Tasks:
1. Survey the repo and report: which modules exist, which import paths are broken, whether src_ecg_1d/data/ exists and what it contains, where PTB-XL lives, whether a GPU is visible to PyTorch, and what checkpoints exist (which training run produced checkpoints/best_model.pt? check its metadata or state_dict keys).
2. Create CLAUDE.md in the repo root with these standing rules:
   - Fold discipline: train on strat_fold 1–8; tune ANYTHING (thresholds, temperature, hyperparameters, judge prompts) on fold 9 only; fold 10 is touched only by final evaluation scripts. The case index is built from folds 1–8 only.
   - Every experiment script takes --seed, writes outputs under results_term/<experiment_name>/, and saves its config + git commit hash next to its results.
   - Long jobs: write the script and give me the command; don't block on runs longer than ~10 minutes.
   - Never overwrite checkpoints/best_model.pt; new checkpoints go in checkpoints/term/.
   - Do not commit data/, indices, or large checkpoints.
   - After every task, explain the key design decisions in plain language so I can defend them in a viva.
3. Fix .gitignore: line 2 "data/" ignores every folder named data, which is why src_ecg_1d/data/ never reached GitHub. Change it to "/data/" (root only), confirm with `git check-ignore -v src_ecg_1d/data/loaders.py` that the package is no longer ignored, and add the package to git. Remove the broken src_ecg_1d.zip LFS pointer if it is unused.
4. Add a tests/ folder with fast smoke tests (pytest): model forward pass on a random (2,12,1000) tensor; dataset loads 3 real records from fold 1; ΔIG runs on one record with steps=8 and returns shape (12, T); evidence extraction returns at least one EvidenceItem.
5. Run the smoke tests and fix only what is needed to make them pass. Commit on branch term-project.

Report back: the survey, anything broken you fixed, anything broken you did NOT fix, and the exact commands to run tests.
```

### Prompt 1 — Full training runs and fold-9 evaluation

```
Read CLAUDE.md and docs/TERM_PROJECT_PLAN.md first.

Goal: a properly trained classifier and a trustworthy fold-9 evaluation. Fold 10 is NOT touched in this prompt; it is evaluated once, at the end of Prompt 2, after calibration and thresholds are frozen.

1. Review src_ecg_1d/train_1d.py and training/trainer_1d.py. Confirm: BCEWithLogitsLoss with pos_weight from the training set only; early stopping on val macro-AUROC (switch from macro-F1 if needed, since F1 depends on the threshold); checkpoints saved to checkpoints/term/; per-epoch metrics CSV. Fix anything that does not match.
2. Extend training/metrics.py with: macro-AUROC and per-class AUROC (sklearn roc_auc_score on probabilities), macro-F1 and per-class F1 at a given threshold vector, and per-class precision/recall. Unit-test them on a tiny hand-made example.
3. Write scripts/evaluate_classifier.py: loads a checkpoint, runs it on a chosen fold (default 9, --fold 10 only when explicitly passed), and saves raw logits, probabilities and labels to results_term/eval/<ckpt_name>_fold<k>.npz plus a JSON of metrics. If a record produces several windows, aggregate window probabilities to record level by mean and say so in the output.
4. Give me the command for a full training run (EPOCHS from config, seed 42). Do not run it yourself if it will take longer than 10 minutes.
5. After I run it, evaluate the best checkpoint on fold 9 only (fold 10 waits for Prompt 2), and produce a short markdown table: per-class AUROC/F1 and macro averages. Add the Strodthoff et al. (2021) PTB-XL superdiagnostic benchmark macro-AUROC as a reference row, verifying the number from the paper rather than from memory.

Report back: what changed in training, metric definitions used, and the results table. Explain why AUROC is threshold-free and why I report both.
```

### Prompt 2 — Per-class thresholds and calibration

```
Read CLAUDE.md first. Use the fold-9 logits saved by scripts/evaluate_classifier.py.

1. Write src_ecg_1d/training/calibration.py:
   - Temperature scaling: a single scalar T fitted on fold-9 logits by minimising BCE (LBFGS on log T so that T stays positive). Also try per-class temperatures and keep the simpler one unless it is clearly better on fold 9.
   - Expected Calibration Error per class (15 equal-width bins) and a reliability diagram per class.
   - Per-class thresholds chosen on fold 9 to maximise per-class F1, computed AFTER calibration.
2. Save calibration params + thresholds to checkpoints/term/calibration.json and make evaluate_classifier.py optionally apply them (--calibration path).
3. Replace the single PREDICTION_THRESHOLD wherever predictions feed downstream code (ΔIG predicted/runner-up selection, prompt builder probabilities) so they use calibrated probabilities. Note: ranking for predicted vs runner-up class should use calibrated probabilities consistently; check whether this changes the runner-up for any records and report how many.
4. Freeze the calibration params and thresholds (commit calibration.json first), then run the project's single fold-10 evaluation: scripts/evaluate_classifier.py --fold 10 --calibration checkpoints/term/calibration.json on the carried-forward checkpoint. Report macro/per-class AUROC and F1 with 0.5 vs tuned thresholds, and ECE before vs after temperature scaling. Save figures to results_term/calibration/. Nothing is re-tuned after this run.

Report back: fitted T, thresholds per class, before/after table, and a plain explanation of why calibration matters when an LLM later says "likely MI".
```

### Prompt 3 — Real beat delineation and segment-level ΔIG

```
Read CLAUDE.md and section 1 of docs/TERM_PROJECT_PLAN.md (problem 2) first.

Problem: estimate_morphology_region() in src_ecg_1d/contrastive/evidence.py assumes every beat is exactly 1 s and starts at t=0. So the P/QRS/ST/T labels attached to evidence, prompts and verification are not physiologically meaningful. Replace it with real delineation.

1. New module src_ecg_1d/segments/delineation.py:
   - Use NeuroKit2 (ecg_clean, ecg_peaks, ecg_delineate with method "dwt"; verify the current API in the installed version) on lead II at the dataset sampling rate (100 Hz; if delineation quality at 100 Hz is poor, test on the 500 Hz version and downsample indices, and report which you chose and why).
   - Because the 12 leads are recorded simultaneously, apply the same segment boundaries to all leads.
   - Output per record: an integer mask of shape (T,) with labels {P, PR, QRS, ST, T, TP/baseline} plus per-beat boundaries.
   - Define ST as J-point (QRS offset) to T onset; where T onset is missing, use J+80 ms clipped by T peak. Document every fallback rule.
   - Return a quality flag: failed / partial / ok, using simple rules (e.g. fewer than 3 beats delineated, missing QRS offsets > 30%). Cache masks to data/cache/segments/ so they're computed once.
2. Segment-level attribution: function aggregate_by_segment(delta_ig (12,T), mask) → a (12 leads × segment types) matrix of summed signed ΔIG and summed |ΔIG|, plus each cell's share of total |ΔIG|.
3. Rewire evidence.py so EvidenceItem.morphology_region comes from the real mask (majority label inside the window). Keep the old heuristic behind a flag only for comparison, and mark it deprecated.
4. Run delineation over fold 9 and fold 10 and report: % ok / partial / failed, broken down by superclass and by the PTB-XL signal-quality columns (static_noise, baseline_drift, burst_noise, electrodes_problems). Plot 6 example records with segment overlays for me to eyeball (2 ok, 2 partial, 2 from MI or CD).
5. Tests: aggregate_by_segment on a synthetic case where you know the answer; mask covers all timesteps.

Report back: failure rates, the fallback rules, and how many evidence windows changed region label versus the old heuristic on 100 fold-9 records.
```

### Prompt 4 — Faithfulness, sanity checks and robustness of ΔIG

```
Read CLAUDE.md first. Depends on Prompts 2–3.

Build src_ecg_1d/evaluation/faithfulness.py and scripts/run_faithfulness.py. Evaluation subset: 300 fold-10 records, stratified by predicted class, delineation quality "ok", fixed seed; save the record list so later experiments reuse it.

Attribution methods to compare (all at the same granularity):
- ΔIG (current: IG_pred − IG_runner-up, channel-mean baseline, IG_STEPS steps)
- IG for the predicted class only
- Gradient × Input
- Random attribution (same shape, 5 seeds)

1. Deletion and insertion curves at lead×segment-cell granularity (cells from Prompt 3). Rank cells by attribution mass (for ΔIG, rank by positive mass, i.e. evidence for the predicted class). Deletion: progressively replace top-ranked cells with the baseline and record the model output after each step. Insertion: start from baseline and add cells back. Report the area under each curve.
   - Output to track: for ΔIG, the logit margin (logit_pred − logit_runner-up), since that is what ΔIG explains; for IG-pred and Grad×Input, logit_pred. ALSO report the margin for every method so they're compared on a common target.
   - Run with two replacement strategies (channel mean, Gaussian-blurred signal) and report both, since masking can push inputs off-distribution.
2. Model-randomization sanity check (Adebayo et al., 2018): re-initialise the classifier head, then cascade back through transformer and CNN stages; compute Spearman rank correlation between the trained-model and randomized-model attributions. Faithful methods should decorrelate.
3. Robustness: (a) IG baselines: zero, channel mean, Gaussian-blurred; (b) input noise at 3 SNR levels. Report rank correlation of segment-level attributions with the default setting. Also check IG completeness (sum of attributions ≈ output difference) to choose enough IG steps.
4. Clinical-signature analysis: per predicted superclass, average share of |ΔIG| per segment type and per lead. State the expected patterns (MI/STTC → ST/T; CD → QRS; HYP → QRS in precordial leads) as hypotheses, and report where they hold and where they don't. Do not tune anything to make them hold.
5. Runner-up check: report how often the runner-up probability is below 0.1 (ΔIG then contrasts against a near-irrelevant class). If common, add a variant that contrasts against the most clinically confusable class and include it in the curves.

Make IG batched across the interpolation steps so this runs in reasonable time. Give me the command for the full run; test on 10 records yourself.

Report back: the AUC table, the sanity-check plot, robustness table, signature heatmaps, and a plain explanation of what each test proves and does NOT prove.
```

### Prompt 5 — Run the RAG pipeline end to end

```
Read CLAUDE.md first. Depends on Prompts 2–3.

1. Check LLM config: confirm the model ID in configs/config_1d.py is valid for the installed anthropic SDK (make one tiny test call). Read the API key from an environment variable; never write keys into files. Pin the model ID and record it in every results folder.
2. Build the textbook index (build_textbook_index.py) and the case index (build_case_index.py, folds 1–8 only, using the calibrated model and the new segment-based evidence). Run with --limit 50 first, then give me the command for the full build.
3. Review ecg_passages.json: how many passages, where they came from, and whether they cover all 5 superclasses. List gaps; do not invent medical content to fill them. Draft additional passages only with a source cited per passage, for me to check.
4. Run run_verification.py end to end on 5 fold-9 records (not fold 10). Fix bugs. Save the prompt, raw LLM output, parsed claims and verification report per record.
5. Update the prompt builder so block 2 reports evidence as lead × segment cells (from Prompt 3) with ΔIG share, and so probabilities are the calibrated ones.

Report back: what broke and how you fixed it, one complete example (prompt → output → verification report) for me to read, and an estimate of the API cost per record.
```

### Prompt 6 — Hallucination evaluation with an independent judge

```
Read CLAUDE.md first. Depends on Prompt 5.

Key design rule: the metric must be INDEPENDENT of the 4-check verifier. The verifier is the intervention; it cannot also be the judge.

1. Define a claim taxonomy and an independent judge in src_ecg_1d/evaluation/hallucination.py:
   - Extract claims from any report (tagged or not) into structured tuples: {type: attribution | waveform | diagnosis | other, lead(s), segment, finding, polarity}. Use an LLM extraction step with a fixed JSON schema, temperature 0, and a different prompt from the generator; save raw extractions.
   - Judge each claim against ground truth for that record, by rules:
     * attribution claims ("V2 ST segment drove the prediction") → supported if that lead×segment cell is in the top-k share of positive ΔIG (k fixed in advance on fold 9);
     * waveform claims ("ST elevation in V2–V4") → supported if measured signal features agree: compute ST deviation at J+60 ms vs PR-segment baseline, QRS duration, R-wave amplitude, from the delineation of Prompt 3; thresholds taken from standard criteria with a citation in a comment;
     * diagnosis claims → supported if consistent with the model's calibrated prediction (and separately report agreement with the true label);
     * unverifiable claims → counted separately, never silently dropped.
   - Metric: hallucination rate = unsupported claims / checkable claims, per report and pooled; also report claims per report.
2. Conditions (same 100 fold-10 records, stratified by predicted class, fixed list saved to disk):
   A. Unconstrained: the LLM gets only the predicted class and calibrated probabilities, and is asked to explain which ECG findings support the diagnosis.
   B. Grounded: full structured prompt (segment evidence + retrieved textbook passages + retrieved cases), no verification.
   C. Grounded + verification: claims failing the verifier are removed, then the report gets ONE regeneration with the failure reasons fed back. Run cumulative ablations (check 1; 1+2; 1+2+3; all 4) and leave-one-out (all except check k).
   D. Retrieval ablation: grounded with evidence only, no retrieved passages/cases.
3. Use the same LLM, temperature, and max tokens across conditions; 2 generation seeds/samples per record so variance can be reported. Cache every LLM call by hash so re-runs are free.
4. Statistics: bootstrap 95% CIs over records; paired comparison between conditions (records are shared).

Run on 5 records yourself; give me the command for the full run with a cost estimate first.

Report back: the results table with CIs, a few examples of hallucinations caught and missed, and a plain explanation of what the numbers can and cannot claim (e.g. "fewer unsupported claims" ≠ "clinically correct").
```

### Prompt 7 — Validate the judge against human labels

```
Read CLAUDE.md first. Depends on Prompt 6.

1. Write scripts/make_annotation_sheet.py: sample 40 reports across conditions A–C (stratified), extract their claims, and write a CSV/sheet for me to annotate by hand with columns: record_id, condition (hidden from me — shuffle and use an opaque id), claim text, the evidence summary and measured waveform features for that record, and empty columns supported (yes/no/unverifiable) and notes.
2. After I fill it in, write scripts/judge_agreement.py: Cohen's kappa and confusion matrix between my labels and the automatic judge, overall and per claim type. List every disagreement.
3. If kappa < 0.6 on any claim type, propose fixes to the judge rules (do not apply them to fold-10 numbers retroactively; re-run on the fold-9 development set and tell me what changed).

Report back: agreement stats and the disagreement list.
```

### Prompt 8 — Second dataset: loader and label mapping (stretch, stops for approval)

```
Read CLAUDE.md first. This is the stretch goal; stop after step 3 for my approval.

1. Research candidate public 12-lead datasets on PhysioNet for a domain-shift / continual-learning experiment, e.g. the Georgia 12-lead set and CPSC2018 from the PhysioNet/CinC Challenge 2020–2021 collection, and Chapman-Shaoxing. For each: number of records, sampling rate, record length, label vocabulary (SNOMED-CT codes in the Challenge versions), license, download size. Verify these from the official pages; cite the URLs. Exclude any source that overlaps PTB-XL.
2. Propose a mapping from each candidate's labels to PTB-XL superclasses (NORM, MI, STTC, CD, HYP) and show, per class, how many records would map. Flag classes with too few records; propose evaluating only on the shared classes if needed.
3. Recommend one dataset with reasons, then STOP and wait for my approval.
4. After approval: write src_ecg_1d/data/second_dataset.py (resample to 100 Hz, same lead order and normalisation as PTB-XL, 10 s windows, patient-level train/val/test split with a fixed seed), plus smoke tests.

Report back: the comparison table, mapping table, and recommendation.
```

### Prompt 9 — Forgetting experiment (stretch)

```
Read CLAUDE.md first. Depends on Prompt 8.

Question: can a retrieval memory adapt the classifier to a new dataset without forgetting PTB-XL, compared with fine-tuning?

Methods (all start from the same PTB-XL checkpoint):
1. Zero-shot: PTB-XL model applied to the new dataset unchanged.
2. Naive fine-tuning on the new dataset's train split (fixed epoch budget, early stopping on new-val).
3. Fine-tuning with replay: mix a fixed fraction of PTB-XL fold 1–8 samples into each batch (standard continual-learning baseline).
4. Retrieval memory: freeze the encoder, take the pooled 256-d embedding, build a FAISS index over PTB-XL folds 1–8 + new-dataset train, predict by similarity-weighted kNN vote over labels (k tuned on validation sets only), and optionally blend with the original head (blend weight tuned on validation).

Metrics on BOTH test sets (PTB-XL fold 10 and new-dataset test), restricted to shared classes: macro-AUROC, macro-F1 with tuned thresholds, plus forgetting = drop in PTB-XL fold-10 macro-AUROC vs the original model. 3 seeds for methods 2–3; report mean ± std.

Note honestly in the write-up that the kNN memory keeps PTB-XL entries, so low forgetting is partly by construction; the real question is whether it reaches competitive accuracy on the new dataset.

Report back: the results table, a forgetting vs new-task accuracy plot, and a plain explanation of the trade-off.
```

### Prompt 10 — Consolidate results

```
Read CLAUDE.md first.

1. Write scripts/make_report_assets.py that regenerates every table and figure for the final report from results_term/ (no re-training): classifier results, calibration, delineation quality, faithfulness curves and AUCs, sanity checks, robustness, clinical signatures, hallucination table with CIs, ablations, judge agreement, and forgetting results if present. Output to results_term/report_assets/.
2. Write docs/RESULTS.md: one section per objective, each stating the claim, the evidence (table/figure reference), and limitations. Separate clearly what existed before this term (classifier, ΔIG, initial RAG/verification code) from what was done this term.
3. Update README.md with how to reproduce each experiment (exact commands, expected runtime, API cost).
4. Check that a fresh clone + data download + the README commands would work: no missing packages, no hard-coded /home paths, requirements.txt complete.
5. Commit and give me the push command.

Report back: list of assets generated and any result that looks suspicious or inconsistent across files.
```
