# From Waveform to Words

Explainable, grounded ECG diagnosis on PTB-XL.

This project asks a simple question: when a deep learning model reads an ECG, can it also tell you why, in a way you can actually check?

The system takes a 10-second, 12-lead ECG and does three things. It predicts which of five diagnostic groups the ECG belongs to: normal, myocardial infarction (MI), ST/T change, conduction disturbance or hypertrophy. It works out which parts of the signal pushed it towards its answer rather than the next most likely one. And it turns that evidence into a short written report in which every sentence is meant to point back to the evidence it came from.

Each part was then tested on whether it really does what it claims, on ECGs the model had never seen.

## How it works

Each part of the pipeline was designed around a specific problem with reading ECGs.

### The classifier

**Why start with convolutions.** Most ECG findings are local shapes: a wide QRS, a raised ST segment, an inverted T wave. Convolutions are built to find local patterns wherever they appear, so a 1-D CNN is the natural first stage. Residual blocks let the network go four stages deep, enough to build up from small pieces of a wave to whole waves, without becoming hard to train. Each stage also shortens the signal, which matters later.

**Why channel attention (ECA).** After the first layer, the 12 leads have been turned into many feature channels, each responding to a different pattern in a different mix of leads. For any one ECG, only some of these channels matter. An inferior infarction shows up in II, III and aVF, an anterior one in V1 to V4, and hypertrophy in the voltages of the chest leads. A plain CNN gives every channel the same fixed weight for every patient. The aim was for the network to look at the whole record first and then decide which channels to turn up and which to turn down for that particular ECG, so the important channels stand out from the rest. Efficient Channel Attention does exactly this: it summarises each channel, compares it with its neighbouring channels, and produces one weight per channel. ECA was chosen over the better-known squeeze-and-excitation block because it does the same job without squeezing the channels through a bottleneck, and it adds only a handful of parameters per stage, which keeps a small model small.

**Why a Transformer on top.** Convolutions only see a short window at a time. Some diagnoses depend on comparing parts of the record that are far apart: whether every beat looks the same, whether the rhythm is regular, whether a change persists or appears only once. A Transformer lets every point in the record look at every other point. Because the CNN has already shortened the signal, this runs over a few dozen steps instead of a thousand samples, so it is cheap. It was kept to two layers, since the dataset is modest (about 17,000 training records) and the convolutions already do most of the work.

**Why five separate probabilities, and why calibrate them.** One ECG can show an old infarction and a conduction block at the same time, so the model scores each of the five groups independently instead of picking one. The groups are unbalanced (hypertrophy is about a quarter as common as normal), so the training loss gives the rarer groups more weight. Raw network outputs also tend to be overconfident, and both the explanation and the report rely on the probabilities, so the probabilities are calibrated. After calibration, a probability of 0.7 means the model is right close to 70% of the time.

### The explanation

**Why contrastive.** A clinician rarely asks "why MI?". They ask "why MI and not hypertrophy?". So the explanation compares the evidence for the predicted group with the evidence for the next most likely one.

**Why Integrated Gradients.** It comes with a built-in check: the attributions have to add up to the change in the model's output, so you can test whether an explanation is numerically sound. Attention weights give no such guarantee. This check is what caught a bug in the original attribution code.

**Why group by lead and wave.** A heatmap over 12,000 samples is not something anyone can read. ECGs are read lead by lead and wave by wave, so the attributions are grouped the same way: by lead, and by part of the beat (P wave, PR, QRS, ST, T), using automatic beat detection to find the boundaries. The result reads like "the QRS in V1 pushed the model towards MI over hypertrophy".

### The report

A language model left alone writes a fluent report that may not describe this patient at all. So the pipeline only gives it what this ECG supports: the prediction and probabilities, the strongest evidence cells, measurements taken directly from the signal (voltages, QRS duration, ST levels), and a few similar cases from the training set. It has to cite the evidence behind every sentence, and a verifier then checks each sentence against what it cites and flags the ones it cannot support.

## What was found

**Can it tell the five groups apart?** Yes, at roughly the level of published models. On held-out ECGs it reached a macro-AUROC of 0.917, against 0.930 for the best single model in the published PTB-XL benchmark (Strodthoff et al., 2021) on the same test fold. After calibration its probabilities match how often it is actually right (calibration error fell from 0.094 to 0.021).

**Do the explanations reflect what the model really uses?** Mostly, yes. Removing the regions the explanation points to changes the model's decision much faster than removing the biggest waves in the signal, and this held in about 87% of ECGs. The catch: how strongly a region is highlighted largely follows how big the wave is. The part you can trust is the direction, meaning which regions argued for the answer and which argued against it.

**Does grounding stop the language model from inventing findings?** Partly. With the evidence in front of it, the share of wrong statements about the waveform dropped from 68% to 19%. But it also said far more, so the number of mistakes per report stayed about the same. Most of the remaining wrong waveform statements (13 of 18) were faithful copies of the pipeline's own measurements, in places where those disagree with the reference measurements. The model also often copied text out of the retrieved example cases, which put another patient's evidence into the report.

## Problems found and fixed along the way

- The inherited starting model had been trained on part of the test set, because the data was split by random windows instead of by patient. Everything was retrained from scratch with proper patient-wise splits.
- A small error in the attribution maths made the explanations numerically unreliable. The completeness check caught it.
- The original code assumed every heartbeat lasted exactly one second, so most of the wave labels were wrong. Real beat detection fixed that.
- A measurement bug read some deep QS complexes as zero, which made one report say a hypertrophy voltage criterion was "not met" when it was met. The verifier passed it, because the sentence matched the (wrong) evidence. Checking is only as good as what you check against.

To keep the evaluation honest, every setting was chosen on a validation fold. The test fold was opened only for the final evaluations, and for the explanations and the reports, how they would be judged was written down before the evaluation was run.

## Try it

You need Python 3.12. From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PTB-XL goes in `data/raw/ptb-xl/`, in the folder name it has when you unzip it. The two PTB-XL+ feature files, `12sl_features.csv` and `unig_features.csv`, go in `data/raw/ptb-xl-plus/features/`. You also need the trained weights and the two search indices. The steps for both are in the reproduction guide.

Then you can follow one ECG through the whole pipeline:

```bash
python -m scripts.demo_pipeline --record 2727
```

It saves the figures, the report and a commentary on each stage. If you just want to read the result, [the saved walkthrough](results_term/demo/2727/WALKTHROUGH.md) is already here.

Full reproduction steps are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## What's in the repo

- `src_ecg_1d/` is the main code: the model, the explanations, the retrieval, the report writer and the verifier.
- `scripts/` has one script per experiment, plus the demo.
- `configs/` has a single file with all the settings.
- `tests/` has the automated tests.
- `results_term/` has the saved results, and the plans written before the final evaluations.
- `checkpoints/term/` has the calibration files. The model weights are not in git.
- `docs/` has the report, the slides and the reproduction guide.

## Report, slides and data

- [Report (PDF)](docs/report/Vivaswan_Rai_Report.pdf)
- [Slides](docs/slides/)
- Results and trained weights: [Google Drive folder](https://drive.google.com/drive/folders/1mr7TOjiczoR9LCvbsV8_yyzjXVOnEJZ5?usp=drive_link) (the weights are in Results_FINAL.zip, under models/)
- [PTB-XL on PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)
- [PTB-XL+ on PhysioNet](https://physionet.org/content/ptb-xl-plus/1.0.1/)

## Limitations

- The language model is small (3 billion parameters) and runs locally. It mostly ignored the instruction to cite its evidence, so the full verifier rejected almost everything it wrote.
- The automatic judge that scored the reports was checked against another AI model on 40 statements, not against human experts.
- Explanations get noisy when two groups score almost the same. In 6.7% of test ECGs the raw scores even put the two groups in the opposite order to the calibrated probabilities.
- Retrieval needs rework. The retrieved cases are too similar to each other, so they add little and give the language model text to copy.
- Nothing was tested on an external dataset, so it is not known how well this carries over to other hospitals or recorders.

## History

The older code this project grew out of lives on the `legacy` branch. It is also kept in the tags `legacy-snapshot-2026-12` and `legacy-main-snapshot-2026-12`.

Commit hashes cited inside the pre-registered protocol files and the saved run records (JSON files) refer to the original history, preserved under tag pre-rewrite-2026-12; commit dates are unchanged.

## Data credit

- PTB-XL: Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset", Scientific Data 7, 154 (2020). [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6)
- PTB-XL+: Strodthoff et al., "PTB-XL+, a comprehensive electrocardiographic feature dataset", Scientific Data 10, 279 (2023). [doi:10.1038/s41597-023-02153-8](https://doi.org/10.1038/s41597-023-02153-8)
