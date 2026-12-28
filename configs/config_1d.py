# configs/config_1d.py
#
# Central configuration for the 1D ECG signal classification pipeline.
#
# Philosophy: all tunable hyperparameters live here.
# Training scripts and evaluation scripts import from this file
# instead of hardcoding constants inline.
#
# To run a new experiment with different settings, change values here
# or override them in a separate experiment config that imports this
# module and patches specific values.

import os

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
# All paths are relative to the repository root.
# If you run training from a different directory, set DATA_ROOT to
# an absolute path or adjust accordingly.

DATA_ROOT = (
    "data/raw/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)

CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results_1d"

# New checkpoints from train_1d.py go here, one sub-folder per run name.
TERM_CHECKPOINT_DIR = os.path.join(CHECKPOINT_DIR, "term")

# Checkpoint used by the explainability / RAG / evaluation scripts.
# Override without editing code:  ECG_CHECKPOINT=checkpoints/term/<run>/best.pt
# Default: the seed carried forward from Prompt 1 (BCE + pos_weight, trained
# on folds 1-8, best epoch by fold-9 macro-AUROC). Seed 42 had the highest
# fold-9 macro-AUROC of seeds 42/43/44 (0.9265 vs 0.9234 / 0.9248);
# see results_term/train/bce_full_fold9_table.md. The checkpoint itself is
# not in git: recreate it with
#   python -m src_ecg_1d.train_1d --run-name bce_full_seed42 --seed 42
DEFAULT_MODEL_CHECKPOINT = os.path.join(TERM_CHECKPOINT_DIR, "bce_full_seed42", "best.pt")
MODEL_CHECKPOINT = os.environ.get("ECG_CHECKPOINT", DEFAULT_MODEL_CHECKPOINT)

# LEGACY checkpoint: Jan-2026 50-epoch CrossEntropy run trained with a random
# window-level split over ALL records (no strat_fold), so it has seen folds
# 9 and 10. Never report a number from it; never overwrite it. Identified by
# content hash so renamed copies are caught too.
LEGACY_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")
LEGACY_CHECKPOINT_SHA256 = "97140dd29b32996b4259d474a50891e572e56ff40bc22c8243208d13056022bb"

# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------

# PTB-XL sampling rate: 100 Hz (lr) or 500 Hz (hr)
SAMPLING_RATE = 100

# Sliding window parameters
# ECG shape: (12 leads, SAMPLING_RATE * 10 seconds) = (12, 1000) at 100 Hz
WINDOW_SIZE = 1000   # timesteps per window
STRIDE = 500         # stride between windows (50% overlap)

# ------------------------------------------------------------------
# Label Mapping
# ------------------------------------------------------------------
# PTB-XL diagnostic superclasses.
# This is the canonical label encoding for the 1D pipeline.
# All scripts should import LABEL_ENCODER from here rather than
# defining their own to avoid ordering inconsistencies.

LABEL_ENCODER = {
    "NORM": 0,
    "MI":   1,
    "STTC": 2,
    "CD":   3,
    "HYP":  4,
}

LABEL_DECODER = {v: k for k, v in LABEL_ENCODER.items()}

CLASS_NAMES = list(LABEL_ENCODER.keys())   # ["NORM", "MI", "STTC", "CD", "HYP"]
NUM_CLASSES = len(CLASS_NAMES)             # 5

# Standard ECG lead names (12-lead)
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# ------------------------------------------------------------------
# Model Architecture
# ------------------------------------------------------------------

IN_CHANNELS = 12      # number of ECG leads
EMBED_DIM = 256       # CNN output channels / Transformer embedding dimension
TRANSFORMER_DEPTH = 2
TRANSFORMER_HEADS = 4
DROPOUT = 0.1

# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2    # AdamW default weight decay
NUM_WORKERS = 2          # 2 saturates the RTX 4050 at batch 32 on this 4-CPU WSL box (scripts/benchmark_training.py)

# Random seed for reproducibility (weight init, augmentation)
RANDOM_SEED = 42

# Single threshold on RAW sigmoid outputs. Used only for the per-epoch training
# log and as the "@0.5" baseline column in scripts/evaluate_classifier.py.
# Every downstream decision (ΔIG targets, prompt probabilities, confusion
# matrices) uses the fold-9 calibration + per-class thresholds in
# checkpoints/term/<run>/calibration.json (src_ecg_1d/training/calibration.py).
PREDICTION_THRESHOLD = 0.5

# Stop training if validation macro-AUROC hasn't improved for this many epochs
EARLY_STOPPING_PATIENCE = 10

# ------------------------------------------------------------------
# Augmentation (applied to training windows only)
# ------------------------------------------------------------------

AUG_AMPLITUDE_SCALE_RANGE = (0.9, 1.1)
AUG_AMPLITUDE_SCALE_P = 0.5

AUG_GAUSSIAN_NOISE_STD = 0.01
AUG_GAUSSIAN_NOISE_P = 0.5

AUG_BASELINE_WANDER_MAX_AMP = 0.05
AUG_BASELINE_WANDER_P = 0.3

AUG_TIME_SHIFT_MAX = 50
AUG_TIME_SHIFT_P = 0.3

# ------------------------------------------------------------------
# Explainability
# ------------------------------------------------------------------

# Number of interpolation steps for Integrated Gradients (midpoint rule).
# Chosen by measured completeness, not assumed: scripts/choose_ig_steps.py on
# 50 random fold-9 records, both ΔIG passes (predicted + runner-up), rule
# "smallest steps with per-pass relative gap median < 5% and p90 < 10%".
# 256 steps: median 1.6%, p90 8.8% (64: 8.9% / 80%; 128: 3.0% / 16.7%;
# 512: 0.7% / 4.7%); ~0.11 s per record for both passes on the RTX 4050.
# Tail: 10/100 passes > 10%, mostly runner-up passes with |Δlogit| < 1.
# See results_term/ig_steps/ig_steps.md.
IG_STEPS = 256

# Default record indices for explainability scripts
# (indices into the records list returned by PTBXLECGLoader.get_records())
EXPLAIN_RECORD_INDICES = [1000, 5020, 8918]

# ------------------------------------------------------------------
# Retrieval (RAG Layers 2-3)
# ------------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Hugging Face commit of EMBEDDING_MODEL, pinned so query embeddings always come
# from the same weights as the built indices (data/indices/case was built
# 2026-12-28 with this revision, the only snapshot in the local HF cache).
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIM = 384
INDEX_DIR = "data/indices"                    # where built indices are saved
TEXTBOOK_PASSAGES_PATH = "src_ecg_1d/retrieval/knowledge_base/ecg_passages.json"
TEXTBOOK_TOP_K = 5
CASE_TOP_K = 5
# Case index used by default. "case" (2026-12-28, d8542f9) embeds class-named
# summaries (text v1); "case_v2" embeds evidence-only text (retrieval/case_text.py).
CASE_INDEX_NAME = "case_v2"
CASE_INDEX_CHECKPOINT_INTERVAL = 500          # checkpoint every N records

# ------------------------------------------------------------------
# Evidence (Layer 1 -> prompt): signed ΔIG over lead x segment cells
# ------------------------------------------------------------------
# A cell's signed share = Σ ΔIG in the cell / Σ |ΔIG| over the whole record.
# Supporting cell: share >= +EVIDENCE_MIN_SHARE; opposing: <= -EVIDENCE_MIN_SHARE.
# Both values were fixed on fold 9 by scripts/choose_evidence_k.py (rule in its
# docstring; results_term/evidence_k/choose_k.md): 1% of the record's |ΔIG| as
# the floor, and the smallest k whose top-k supporting cells cover >= 90% of
# the supporting share in at least 75% of fold-9 records -> k = 5.
EVIDENCE_TOP_K = 5
EVIDENCE_MIN_SHARE = 0.01
# Contrast class: the runner-up, unless its calibrated probability is below
# this, in which case the pre-registered confusable class (PROTOCOL.md §9).
CONTRAST_MIN_PROB = 0.1
CONFUSABLE_CLASS = {"NORM": "MI", "MI": "NORM", "STTC": "MI", "CD": "NORM", "HYP": "STTC"}

# ------------------------------------------------------------------
# Generation (RAG Layer 4)
# ------------------------------------------------------------------

# Provider switch: "gemini" (Google Gemini API, free tier) or "anthropic".
# Keys come from the environment only (GEMINI_API_KEY / ANTHROPIC_API_KEY),
# never from a file. LLM_MODEL / LLM_MODEL_VERSION below follow the switch.
LLM_PROVIDER = "gemini"
LLM_SYSTEM_PROMPT_PATH = "src_ecg_1d/generation/prompts/system_prompt.txt"
LLM_CACHE_DIR = os.path.join("data", "cache", "llm")   # responses keyed by SHA-256 of the full request

# --- Gemini (free tier). NOTE: free-tier prompts and responses may be used by
# Google to improve its products; PTB-XL is public and de-identified, so this
# is acceptable here (docs/LLM_PROVIDER.md). Never send non-public data.
# Model chosen 2026-12-27 from the key's model list (scripts/check_llm.py):
# listed as "Stable" on Google's models page. gemini-2.5-flash was NOT used:
# it is deprecated and silently routed to gemini-3.5-flash-lite.
# Local LLM (hallucination evaluation, 2026-12-28): transformers on the RTX 4050 (6 GB), greedy
# decoding, fixed new-token budget, the model's own chat template. Pinned by revision.
LOCAL_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LOCAL_LLM_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
LOCAL_LLM_QUANT = "4bit"          # "4bit" (bitsandbytes nf4, fp16 compute) | "fp16"
LOCAL_LLM_MAX_NEW_TOKENS = 600

GEMINI_MODEL = "gemini-3.6-flash"
GEMINI_MODEL_VERSION = "3.6-flash-07-2026"   # Models API `version`; checked at client start-up
GEMINI_TEMPERATURE = 0.0                     # lowest supported (range 0-2)
GEMINI_SEED = 0
GEMINI_THINKING_LEVEL = "medium"             # fixed; thinking tokens count against max_output_tokens
GEMINI_MAX_OUTPUT_TOKENS = 16384             # fixed; covers thinking + the visible report
# Client-side throttle, kept below the free-tier RPM (limits are per project and
# shown only in AI Studio; RPD resets at midnight Pacific time).
GEMINI_RPM = 4
GEMINI_MAX_RETRIES = 5                       # exponential backoff on per-minute 429s / 5xx
GEMINI_BACKOFF_BASE_S = 15.0

# --- Anthropic (not used while LLM_PROVIDER = "gemini")
ANTHROPIC_MODEL = "claude-opus-5-5"
ANTHROPIC_EFFORT = "medium"
ANTHROPIC_MAX_TOKENS = 16000
ANTHROPIC_PRICE_PER_MTOK = {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20}

LLM_MODEL = GEMINI_MODEL if LLM_PROVIDER == "gemini" else ANTHROPIC_MODEL
LLM_MODEL_VERSION = GEMINI_MODEL_VERSION if LLM_PROVIDER == "gemini" else ANTHROPIC_MODEL

# ------------------------------------------------------------------
# Verification (RAG Layer 5)
# ------------------------------------------------------------------

SEMANTIC_SIMILARITY_WARN_THRESHOLD = 0.5
SEMANTIC_SIMILARITY_FAIL_THRESHOLD = 0.3
ATTRIBUTION_SIGNIFICANCE_PERCENTILE = 75.0    # for Check 4
VERIFICATION_OUTPUT_DIR = os.path.join(RESULTS_DIR, "verification")
