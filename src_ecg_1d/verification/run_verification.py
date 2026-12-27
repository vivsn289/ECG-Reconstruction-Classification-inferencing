# src_ecg_1d/verification/run_verification.py
#
# DEPRECATED entry point. It used to pick records by EXPLAIN_RECORD_INDICES,
# i.e. positions in the WHOLE PTB-XL list (any fold, fold 10 included), and the
# old |ΔIG|-percentile evidence. The end-to-end pipeline now lives in
# src_ecg_1d/rag_pipeline.py and is driven, on fold 9 only, by
#   python -m scripts.run_rag_dev --seed 0
# This module forwards there.

from scripts.run_rag_dev import main

if __name__ == "__main__":
    main()
