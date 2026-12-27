# scripts/choose_evidence_k.py
#
# Fix EVIDENCE_MIN_SHARE and EVIDENCE_TOP_K (configs/config_1d.py) on FOLD 9.
#
# Input: the fold-9 signed ΔIG cell sums saved by the exploratory run
# (results_term/faithfulness/exploratory/fold9_cells.npz: all 2137 fold-9
# records with delineation ok/partial, 12 leads x 7 cell types, for the
# runner-up AND the confusable contrast; IG_STEPS, channel-mean baseline).
# No model is run. Fold 10 is not read.
#
# Contrast per record = the rule used by the evidence extractor: runner-up,
# unless its calibrated probability < CONTRAST_MIN_PROB (0.1), then the
# confusable class.
#
# Cell signed share = Σ ΔIG in cell / Σ |ΔIG| over all cells of the record.
#
# Rule (fixed before running this script):
#   tau (EVIDENCE_MIN_SHARE) = 0.01, set a priori: a cell must carry at least
#     1% of the record's total |ΔIG| to be called supporting / opposing (84
#     cells share the total, so 1% is roughly "an average cell"). This script
#     only reports how it behaves.
#   k (EVIDENCE_TOP_K) = the smallest k in 1..10 such that, in at least 75%
#     of fold-9 records with >= 1 supporting cell, the top-k supporting cells
#     hold >= 90% of the summed share of all supporting cells.
#
#   python -m scripts.choose_evidence_k --seed 0

import argparse
import json
import os

import numpy as np

from configs.config_1d import CLASS_NAMES, CONTRAST_MIN_PROB
from src_ecg_1d.utils.run_logging import save_run_config

SRC = os.path.join("results_term", "faithfulness", "exploratory", "fold9_cells.npz")
OUT = os.path.join("results_term", "evidence_k")
TAU = 0.01
COVER, QUANT = 0.90, 0.25


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0, help="unused (no randomness); kept for the run convention")
    args = p.parse_args(argv)

    z = np.load(SRC)
    n = len(z["pred"])
    p_ru = z["probs"][np.arange(n), z["ru"]]
    use_conf = p_ru < CONTRAST_MIN_PROB
    S = np.where(use_conf[:, None, None], z["signed_conf"], z["signed_dig"]).astype(np.float64)
    A = np.where(use_conf[:, None, None], z["abs_conf"], z["abs_dig"]).astype(np.float64)
    share = S / A.sum((1, 2))[:, None, None]
    net = share.sum((1, 2))
    flat = share.reshape(n, -1)

    n_sup = (flat >= TAU).sum(1)
    n_opp = (flat <= -TAU).sum(1)
    cover = {}
    for k in range(1, 11):
        c = [np.sort(r[r >= TAU])[::-1][:k].sum() / r[r >= TAU].sum() for r in flat if (r >= TAU).any()]
        cover[k] = (float(np.median(c)), float(np.quantile(c, QUANT)))
    k_star = next(k for k in range(1, 11) if cover[k][1] >= COVER)

    by_class = {}
    for c, name in enumerate(CLASS_NAMES):
        m = z["pred"] == c
        by_class[name] = {"n": int(m.sum()), "median_supporting": float(np.median(n_sup[m])),
                          "median_opposing": float(np.median(n_opp[m])),
                          "frac_total_net_negative": float((net[m] < 0).mean()),
                          "frac_fewer_than_2_supporting": float((n_sup[m] < 2).mean()),
                          "frac_weak_flag": float(((net[m] < 0) | (n_sup[m] < 2)).mean()),
                          "frac_confusable_contrast": float(use_conf[m].mean())}

    os.makedirs(OUT, exist_ok=True)
    res = {"source": SRC, "n_records": int(n), "tau": TAU, "coverage_rule": f">= {COVER} in >= {1 - QUANT:.0%} of records",
           "k_chosen": k_star, "coverage_by_k": {k: {"median": v[0], "p25": v[1]} for k, v in cover.items()},
           "by_predicted_class": by_class, "frac_confusable_contrast": float(use_conf.mean())}
    json.dump(res, open(os.path.join(OUT, "choose_k.json"), "w"), indent=2)

    L = ["# Evidence k and minimum cell share (fold 9)", "",
         f"Source: `{SRC}` ({n} fold-9 records, delineation ok/partial). No model run; fold 10 not read.",
         f"Contrast: runner-up, or the confusable class when runner-up probability < {CONTRAST_MIN_PROB} "
         f"({use_conf.mean():.1%} of records).", "",
         f"Rule (fixed before running): tau = {TAU} (a priori); k = smallest k whose top-k supporting cells hold "
         f">= {COVER:.0%} of the supporting share in >= {1 - QUANT:.0%} of records.", "",
         f"**Chosen: k = {k_star}, tau = {TAU}.**", "",
         "| k | median coverage | 25th percentile |", "|---|---|---|"]
    L += [f"| {k} | {v[0]:.2f} | {v[1]:.2f} |" for k, v in cover.items()]
    L += ["", "Per predicted class (tau = 0.01):", "",
          "| class | n | median supporting | median opposing | total net < 0 | < 2 supporting | either (weak-evidence flag) | confusable contrast |",
          "|---|---|---|---|---|---|---|---|"]
    for name, b in by_class.items():
        L.append(f"| {name} | {b['n']} | {b['median_supporting']:.0f} | {b['median_opposing']:.0f} | "
                 f"{b['frac_total_net_negative']:.1%} | {b['frac_fewer_than_2_supporting']:.1%} | "
                 f"{b['frac_weak_flag']:.1%} | {b['frac_confusable_contrast']:.1%} |")
    L += ["", "Reading: STTC-predicted records almost always have a negative total net ΔIG (the flat channel-mean "
          "baseline already resembles STTC), so their prompts carry the explicit negative-total warning."]
    open(os.path.join(OUT, "choose_k.md"), "w").write("\n".join(L) + "\n")
    save_run_config(OUT, vars(args), {"k_chosen": k_star})
    print("\n".join(L))


if __name__ == "__main__":
    main()
