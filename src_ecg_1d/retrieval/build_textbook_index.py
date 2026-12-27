# src_ecg_1d/retrieval/build_textbook_index.py
#
# Build Index A (textbook passages) from knowledge_base/ecg_passages.json only
# (draft_passages_FOR_REVIEW.json is never read).
#
#   python -m src_ecg_1d.retrieval.build_textbook_index --seed 0

import argparse
import os

from configs.config_1d import INDEX_DIR, TEXTBOOK_PASSAGES_PATH
from src_ecg_1d.retrieval.embedder import Embedder
from src_ecg_1d.retrieval.textbook_index import TextbookIndex
from src_ecg_1d.utils.checkpoints import file_sha256
from src_ecg_1d.utils.run_logging import save_run_config

OUTPUT_DIR = os.path.join(INDEX_DIR, "textbook")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic); run convention")
    args = ap.parse_args(argv)
    print(f"[INFO] Building textbook index from {TEXTBOOK_PASSAGES_PATH}")
    index = TextbookIndex(Embedder())
    index.build(TEXTBOOK_PASSAGES_PATH)
    index.save(OUTPUT_DIR)
    meta = {"n_passages": len(index.passages), "passages_sha256": file_sha256(TEXTBOOK_PASSAGES_PATH),
            "n_with_source": sum(1 for p in index.passages if p.source), "out_dir": OUTPUT_DIR}
    save_run_config(os.path.join("results_term", "rag_indices", "textbook"), vars(args), meta)
    print(f"[DONE] Indexed {len(index.passages)} passages ({index.index.ntotal} vectors, dim {index.index.d}) -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
