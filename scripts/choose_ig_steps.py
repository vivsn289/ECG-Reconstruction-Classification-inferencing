# scripts/choose_ig_steps.py
#
# Choose IG_STEPS by measuring Integrated-Gradients completeness on fold 9.
#
# For each of N random fold-9 records (fixed seed), ΔIG runs two IG passes:
# the predicted and the runner-up class (top two CALIBRATED probabilities of
# the frozen model, as in contrastive/delta_ig.py), with the channel-mean
# baseline. For each pass and each step count we measure
#     rel_gap = |Σ IG − (logit_c(x) − logit_c(baseline))| / |logit_c(x) − logit_c(baseline)|
# (explainability.integrated_gradients.completeness_gap), plus the gap of
# ΔIG itself against the logit-margin difference, and wall time per record
# (both passes).
#
# Rule (fixed before running): the smallest step count whose per-pass
# rel_gap has median < 5% AND 90th percentile < 10%.
#
# Usage:  python -m scripts.choose_ig_steps --seed 0 --n-records 50

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from configs.config_1d import DATA_ROOT, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE, STRIDE, WINDOW_SIZE
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.data.windowing import sliding_window
from src_ecg_1d.explainability.integrated_gradients import completeness_gap, integrated_gradients
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.training.calibration import load_calibration_for_checkpoint, record_prediction
from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT_DIR = os.path.join("results_term", "ig_steps")
STEPS = (64, 128, 256, 512)
MEDIAN_MAX, P90_MAX = 0.05, 0.10


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-records", type=int, default=50)
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    git = require_clean_tree(args.allow_dirty, "IG-steps study")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    calibration = load_calibration_for_checkpoint(args.checkpoint)

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    fold9 = [r for r in loader.get_records() if r["strat_fold"] == 9]
    rng = np.random.default_rng(args.seed)
    chosen = [fold9[i] for i in sorted(rng.choice(len(fold9), args.n_records, replace=False))]

    rows = []
    for rec in chosen:
        ecg = loader.load_ecg(rec["record_path"])
        w = sliding_window(ecg, WINDOW_SIZE, STRIDE)
        assert len(w) == 1, "PTB-XL 100 Hz records are one window"
        x = torch.tensor(w[0], dtype=torch.float32).unsqueeze(0).to(device)
        base = x.mean(dim=-1, keepdim=True).expand_as(x)
        with torch.no_grad():
            logits = model(x)[0].float().cpu().numpy()
        pred = record_prediction(logits[None], calibration)
        targets = {"pred": pred["pred_class"], "runner_up": pred["runner_up_class"]}
        for steps in STEPS:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            igs = {k: integrated_gradients(model, x, c, base, steps) for k, c in targets.items()}
            if device.type == "cuda":
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            row = {"ecg_id": int(rec["ecg_id"]), "steps": steps, "seconds_two_passes": secs}
            for k, c in targets.items():
                g = completeness_gap(model, x, base, c, igs[k])
                row[f"{k}_rel_gap"], row[f"{k}_delta_f"] = g["rel_error"], g["delta_f"]
            d_sum = float((igs["pred"] - igs["runner_up"]).sum())
            d_f = row["pred_delta_f"] - row["runner_up_delta_f"]
            row["delta_ig_rel_gap"] = abs(d_sum - d_f) / max(abs(d_f), 1e-12)
            rows.append(row)
        print(f"  ecg_id {rec['ecg_id']}: " + ", ".join(
            f"{r['steps']}: {max(r['pred_rel_gap'], r['runner_up_rel_gap']):.3f}" for r in rows[-len(STEPS):]))

    summary, chosen_steps = {}, None
    for steps in STEPS:
        rs = [r for r in rows if r["steps"] == steps]
        per_pass = np.array([r["pred_rel_gap"] for r in rs] + [r["runner_up_rel_gap"] for r in rs])
        dig = np.array([r["delta_ig_rel_gap"] for r in rs])
        s = {"n_passes": int(per_pass.size),
             "pass_rel_gap_median": float(np.median(per_pass)),
             "pass_rel_gap_p90": float(np.percentile(per_pass, 90)),
             "pass_rel_gap_max": float(per_pass.max()),
             "pred_rel_gap_median": float(np.median([r["pred_rel_gap"] for r in rs])),
             "runner_up_rel_gap_median": float(np.median([r["runner_up_rel_gap"] for r in rs])),
             "delta_ig_rel_gap_median": float(np.median(dig)),
             "delta_ig_rel_gap_p90": float(np.percentile(dig, 90)),
             "seconds_per_record_median": float(np.median([r["seconds_two_passes"] for r in rs])),
             "seconds_per_record_mean": float(np.mean([r["seconds_two_passes"] for r in rs]))}
        s["meets_rule"] = bool(s["pass_rel_gap_median"] < MEDIAN_MAX and s["pass_rel_gap_p90"] < P90_MAX)
        summary[str(steps)] = s
        if s["meets_rule"] and chosen_steps is None:
            chosen_steps = steps

    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"rule": f"smallest steps with per-pass relative completeness gap median < {MEDIAN_MAX} "
                   f"and 90th percentile < {P90_MAX}", "chosen_steps": chosen_steps, "summary": summary,
           "records": [int(r["ecg_id"]) for r in chosen], "rows": rows, "device": str(device),
           "checkpoint": args.checkpoint, "checkpoint_sha256": file_sha256(args.checkpoint),
           "git": git, "args": vars(args), "command": " ".join(sys.argv), "config_1d": config_snapshot()}
    with open(os.path.join(OUT_DIR, "ig_steps.json"), "w") as f:
        json.dump(out, f, indent=2)

    L = ["# IG_STEPS from completeness on fold 9", "",
         f"{args.n_records} random fold-9 records (seed {args.seed}), 2 IG passes each (predicted and runner-up, "
         f"calibrated ranking), channel-mean baseline, {device}. Rule: {out['rule']}.", "",
         "| steps | pass gap median | pass gap p90 | pass gap max | ΔIG gap median | ΔIG gap p90 | s / record (2 passes) | meets rule |",
         "|---|---|---|---|---|---|---|---|"]
    for steps in STEPS:
        s = summary[str(steps)]
        L.append(f"| {steps} | {100 * s['pass_rel_gap_median']:.2f}% | {100 * s['pass_rel_gap_p90']:.2f}% | "
                 f"{100 * s['pass_rel_gap_max']:.1f}% | {100 * s['delta_ig_rel_gap_median']:.2f}% | "
                 f"{100 * s['delta_ig_rel_gap_p90']:.2f}% | {s['seconds_per_record_median']:.2f} | {s['meets_rule']} |")
    L += ["", f"**Chosen IG_STEPS = {chosen_steps}**", ""]
    with open(os.path.join(OUT_DIR, "ig_steps.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
