# Results

Every experiment saved its results in its own folder. This page explains what each folder is for, in the order the pipeline runs. The most important folders are eval/, faithfulness/fold10/, halluc/ and demo/2727/.

Data split: folds 1 to 8 for training, fold 9 for every choice and setting, fold 10 used once for the final tests.

## 1. Building the classifier
- train/: training curves and logs for the three seeds.
- benchmark_training/: time and memory used on a 6 GB laptop GPU.
- calibration/: before-and-after calibration, with plots.
- frozen/: the exact models and settings locked before the final test.
- eval/: the final scores for each seed. Open fold10_summary.md. Main result: macro-AUROC 0.917.

## 2. Building the explanation
- ig_steps/: how many calculation steps the attribution needs (256).
- evidence_k/: how many evidence regions the report generator gets (5).
- segments/: how accurate the automatic P, QRS and T boundaries are, compared with PTB-XL+.
- features/: checks of the measured values (voltages, intervals) against PTB-XL+.

## 3. Testing the explanation
- faithfulness/PROTOCOL.md: the test plan, written before the test was run.
- faithfulness/fold9_dev/: trial run on the validation fold.
- faithfulness/fold10/: the final test. Open REPORT.md. Main result: the explanation beats ranking by wave size in 87 to 88% of ECGs.
- faithfulness/EXPLORATORY.md and exploratory/: extra analysis of which waves favour which diagnosis, with expectations written down first.

## 4. Building the report generator (development)
These are development runs, used to build and debug the report generator. They are not final results.

- knowledge_base/: a review of the ECG text passages written for the generator, and what they lack.
- llm_check/: a short test that the online language model answers.
- rag_indices/: records of how each search index was built, and a comparison of two versions.
- rag_dev/: the first trial, on 5 ECGs, with only 50 past cases to search.
- rag_dev_v2/: the same 5 ECGs again, with all 17,084 training cases to search.
- rag_dev_v3/: the list of ECGs picked for improving the checker, and the log of what was fixed.
- rag_dev_v3_devA/: reports for 16 of those ECGs, checked before the fixes.
- rag_dev_v3_devA_after/: the same 16 reports, checked after the fixes.

Each ECG folder in these holds prompt.md (what the model was given), raw_output.md (what it wrote) and verification.md (what the checker said).

## 5. Testing the report generator
- halluc/: the final hallucination test on 60 test ECGs. Open RESULTS.md. Main result: wrong waveform statements fell from 68% to 19% when the model was given the evidence. PROTOCOL_HALLUC.md is the plan written before generation; DEVIATIONS.md lists every change made after it. The agreement labels here come from an AI annotator, not human experts.

## 6. Examples
- demo/2727/: one ECG followed through every step. Open WALKTHROUGH.md.
- posthoc_demo/: two extra checks prompted by the demo (not planned in advance).

## Files you will see in many folders
- run_config.json: the exact command, seed and code version that produced the folder.
- .json files: the same numbers in machine-readable form.
- .npz files: raw arrays (model outputs, attribution values), for recomputing anything.
