# scripts/run_faithfulness.py
#
# Faithfulness evaluation of ΔIG and comparison methods at lead x segment-cell
# granularity. Every choice is fixed in results_term/faithfulness/PROTOCOL.md.
#
#   fold 9  (development, subset D):  python -m scripts.run_faithfulness --fold 9 --n-records 150 --seed 0
#   fold 10 (final, ONCE, subset T):  python -m scripts.run_faithfulness --fold 10 --n-records 300 --seed 0
#
# Fold 10 refuses to run unless: --fold 10 is passed explicitly, the tree is
# clean (no --allow-dirty), the checkpoint + calibration are the frozen pair
# of results_term/frozen/frozen.json, PROTOCOL.md is committed and
# unmodified, n = 300 with no --limit, and no fold-10 result exists yet.
#
# Per record (one 1000-sample window at 100 Hz):
#   - calibrated top-2 classes (pred, runner-up) and the confusable class
#   - IG passes on the trained model, batched across records and steps:
#       pred / runner-up / confusable with the channel-mean baseline (default),
#       pred / runner-up with zero and blurred baselines (robustness),
#       pred / runner-up on noisy inputs at 3 SNRs (robustness),
#     and pred / runner-up on each of the 7 cascade-randomized models (sanity)
#   - Gradient x Input for pred on the same inputs/models
#   - deletion + insertion curves for every method with two replacements
# Raw outputs: <out>/raw.npz (git-ignored) + <out>/records.json; tables and
# figures from src_ecg_1d/evaluation/faithfulness_report.py.

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from configs.config_1d import CLASS_NAMES, DATA_ROOT, IG_STEPS, MODEL_CHECKPOINT, NUM_CLASSES, SAMPLING_RATE
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.evaluation import faithfulness as F
from src_ecg_1d.explainability.integrated_gradients import gradient_x_input, integrated_gradients_batch
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.segments.delineation import record_delineation
from src_ecg_1d.training.calibration import calibration_path_for, load_calibration_for_checkpoint
from src_ecg_1d.utils.checkpoints import file_sha256, load_model_checkpoint
from src_ecg_1d.utils.run_logging import config_snapshot, require_clean_tree

OUT_ROOT = os.path.join("results_term", "faithfulness")
PROTOCOL = os.path.join(OUT_ROOT, "PROTOCOL.md")
CURVE_METHODS = ["dig", "dig_pos", "ig_pred", "gxi", "amp"] + [f"rand{j}" for j in range(F.N_RANDOM)] + ["dig_conf"]
REPLACEMENTS = ["mean", "blur"]
MODES = ["deletion", "insertion"]
MAX_CELLS = 12 * F.N_TYPES


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, default=9, choices=(9, 10), help="9 = development (default); 10 = final, once")
    p.add_argument("--n-records", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="process only the first N subset records (timing/dev)")
    p.add_argument("--out-name", default=None, help="results_term/faithfulness/<name> (default fold9_dev / fold10)")
    p.add_argument("--checkpoint", default=MODEL_CHECKPOINT)
    p.add_argument("--chunk", type=int, default=8, help="records per batched IG call")
    p.add_argument("--ig-batch", type=int, default=256, help="interpolation points per forward/backward")
    p.add_argument("--allow-dirty", action="store_true")
    return p.parse_args(argv)


def fold10_guards(args):
    from scripts.evaluate_classifier import check_frozen
    if args.allow_dirty:
        raise SystemExit("[ERROR] fold 10 refuses --allow-dirty.")
    if args.limit is not None or args.n_records != 300:
        raise SystemExit("[ERROR] fold 10 is the final run: --n-records 300 and no --limit.")
    entry = check_frozen(args.checkpoint, calibration_path_for(args.checkpoint))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", PROTOCOL], capture_output=True).returncode == 0
    unchanged = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PROTOCOL]).returncode == 0
    if not (tracked and unchanged):
        raise SystemExit(f"[ERROR] {PROTOCOL} must be committed and unmodified before the fold-10 run.")
    return entry


def select_subset(ids, pred, eligible, n, seed):
    """Equal allocation per predicted class (n / 5 each), sampled without
    replacement from eligible records; a class with too few eligible records
    gives all it has, and its deficit is spread one record at a time over the
    other classes in class order (only those with records to spare)."""
    rng = np.random.default_rng(seed)
    pools = {c: [i for i in np.flatnonzero((pred == c) & eligible)] for c in range(NUM_CLASSES)}
    quota = {c: n // NUM_CLASSES for c in range(NUM_CLASSES)}
    for c in range(n % NUM_CLASSES):
        quota[c] += 1
    deficit = sum(max(0, quota[c] - len(pools[c])) for c in pools)
    quota = {c: min(quota[c], len(pools[c])) for c in pools}
    while deficit > 0:
        spare = [c for c in pools if len(pools[c]) > quota[c]]
        if not spare:
            break
        for c in spare:
            if deficit == 0:
                break
            quota[c] += 1
            deficit -= 1
    chosen = []
    for c in range(NUM_CLASSES):
        pool = np.array(pools[c])
        pick = rng.choice(len(pool), quota[c], replace=False) if quota[c] else []
        chosen += [int(pool[k]) for k in sorted(pick)]
    return sorted(chosen, key=lambda i: int(ids[i])), quota


def cell_masks_tensor(cmask, device, T):
    m = torch.zeros(MAX_CELLS, 12, T, dtype=torch.bool, device=device)
    cm = torch.as_tensor(cmask, device=device)
    for t in range(F.N_TYPES):
        sel = cm == t
        for lead in range(12):
            m[lead * F.N_TYPES + t, lead] = sel
    return m


def main(argv=None):
    args = parse_args(argv)
    git = require_clean_tree(args.allow_dirty, f"faithfulness fold {args.fold}")
    frozen = fold10_guards(args) if args.fold == 10 else None
    name = args.out_name or ("fold10" if args.fold == 10 else "fold9_dev")
    out_dir = os.path.join(OUT_ROOT, name)
    if args.fold == 10 and os.path.exists(os.path.join(out_dir, "records.json")):
        raise SystemExit(f"[ERROR] {out_dir} already holds a fold-10 result; the final run happens once.")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()

    model = ECGClassifier1D(num_classes=NUM_CLASSES)
    load_model_checkpoint(model, args.checkpoint, "cpu", refuse_contaminated=True)
    model.to(device).eval()
    cal = load_calibration_for_checkpoint(args.checkpoint)
    # cumulative cascade: stage k has CASCADE[:k] re-initialised (a frozen copy per stage)
    rand_models = [(n, copy.deepcopy(m)) for n, m in F.randomized_models(model, seed=args.seed)]

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    recs = [r for r in loader.get_records() if r["strat_fold"] == args.fold]
    ids = np.array([int(r["ecg_id"]) for r in recs])
    X_all = np.stack([loader.load_ecg(r["record_path"]) for r in recs])          # (N, 12, 1000)
    assert X_all.shape[1:] == (12, 1000), "100 Hz PTB-XL records are one 1000-sample window"
    logits_all = F.forward_logits(model, torch.tensor(X_all, device=device)).cpu().numpy().astype(np.float64)
    probs_all = cal.probs(logits_all)
    order_all = np.argsort(-probs_all, axis=1, kind="mergesort")
    pred_all, ru_all = order_all[:, 0], order_all[:, 1]
    dels = [record_delineation(r) for r in recs]
    quality = np.array([d.quality for d in dels])
    eligible = quality != "failed"
    t_prep = time.perf_counter() - t_start

    chosen, quota = select_subset(ids, pred_all, eligible, args.n_records, args.seed)
    failed_by_pred = {CLASS_NAMES[c]: int(np.sum((pred_all == c) & ~eligible)) for c in range(NUM_CLASSES)}
    subset = {"fold": args.fold, "seed": args.seed, "n": len(chosen), "quota": {CLASS_NAMES[c]: q for c, q in quota.items()},
              "rule": "equal allocation per calibrated top-1 class; delineation quality ok or partial; "
                      "numpy default_rng(seed).choice without replacement within class",
              "fold_records": int(len(recs)), "fold_failed": int((~eligible).sum()), "failed_by_pred": failed_by_pred,
              "fold_quality_counts": {q: int((quality == q).sum()) for q in ("ok", "partial", "failed")},
              "fold_pred_counts": {CLASS_NAMES[c]: int((pred_all == c).sum()) for c in range(NUM_CLASSES)},
              "records": [{"ecg_id": int(ids[i]), "pred": CLASS_NAMES[pred_all[i]], "quality": str(quality[i])}
                          for i in chosen]}
    for path in [os.path.join(out_dir, "subset.json")] + \
            ([os.path.join(OUT_ROOT, f"subset_fold{args.fold}.json")] if args.out_name is None else []):
        with open(path, "w") as f:
            json.dump(subset, f, indent=2)
    # all-fold runner-up statistic (calibrated), for the runner-up check
    p_ru_all = probs_all[np.arange(len(ids)), ru_all]

    if args.limit:
        chosen = chosen[:args.limit]
    print(f"fold {args.fold}: {len(recs)} records, {int((~eligible).sum())} failed delineation; subset {len(chosen)} "
          f"(quota {subset['quota']}); prep {t_prep:.1f} s on {device}")

    conf_idx = {CLASS_NAMES.index(k): CLASS_NAMES.index(v) for k, v in F.CONFUSABLE.items()}
    T = X_all.shape[2]
    rows, arrays = [], {}

    def put(key, i, val):
        arrays.setdefault(key, [None] * len(chosen))[i] = val

    t_records = time.perf_counter()
    chunk_times = []
    for c0 in range(0, len(chosen), args.chunk):
        tc = time.perf_counter()
        idx = chosen[c0:c0 + args.chunk]
        B = len(idx)
        x_np = X_all[idx]
        pred, ru = pred_all[idx], ru_all[idx]
        conf = np.array([conf_idx[int(c)] for c in pred])
        need_conf = conf != ru
        bm = np.stack([F.channel_mean(x) for x in x_np])
        bb = np.stack([F.blurred(x) for x in x_np])
        noisy = {s: np.stack([F.add_noise(x, s, np.random.default_rng([args.seed, int(ids[i]), k]))
                              for x, i in zip(x_np, idx)]) for k, s in enumerate(F.SNR_DB)}

        # ---- IG passes on the trained model, one batched call
        items = []                                  # (key, record position, input, baseline, target)
        for b in range(B):
            items += [("ig_pred", b, x_np[b], bm[b], pred[b]), ("ig_ru", b, x_np[b], bm[b], ru[b])]
            if need_conf[b]:
                items.append(("ig_conf", b, x_np[b], bm[b], conf[b]))
            for bl, base in (("zero", np.zeros_like(x_np[b])), ("blur", bb[b])):
                items += [(f"ig_pred_{bl}", b, x_np[b], base, pred[b]), (f"ig_ru_{bl}", b, x_np[b], base, ru[b])]
            for s in F.SNR_DB:
                xn = noisy[s][b]
                items += [(f"ig_pred_snr{s:g}", b, xn, F.channel_mean(xn), pred[b]),
                          (f"ig_ru_snr{s:g}", b, xn, F.channel_mean(xn), ru[b])]

        def run_ig(m, its):
            xs = torch.tensor(np.stack([it[2] for it in its]), device=device)
            bs = torch.tensor(np.stack([it[3] for it in its]), device=device)
            tg = [int(it[4]) for it in its]
            return integrated_gradients_batch(m, xs, tg, bs, IG_STEPS, args.ig_batch).cpu().numpy()

        ig = run_ig(model, items)
        maps = [dict() for _ in range(B)]
        for (key, b, *_), a in zip(items, ig):
            maps[b][key] = a
        for b in range(B):
            if not need_conf[b]:
                maps[b]["ig_conf"] = maps[b]["ig_ru"]
        # Gradient x Input (pred) on clean and noisy inputs
        gx_in = np.concatenate([x_np] + [noisy[s] for s in F.SNR_DB])
        gx = gradient_x_input(model, torch.tensor(gx_in, device=device), list(pred) * (1 + len(F.SNR_DB))).cpu().numpy()
        for b in range(B):
            maps[b]["gxi"] = gx[b]
            for k, s in enumerate(F.SNR_DB):
                maps[b][f"gxi_snr{s:g}"] = gx[(k + 1) * B + b]
        # Sanity: cascade-randomized models
        san_items = [(None, b, x_np[b], bm[b], t) for b in range(B) for t in (pred[b], ru[b])]
        for k, (stage, rm) in enumerate(rand_models, start=1):
            a = run_ig(rm, san_items)
            g = gradient_x_input(rm, torch.tensor(x_np, device=device), list(pred)).cpu().numpy()
            for b in range(B):
                maps[b][f"ig_pred_s{k}"], maps[b][f"ig_ru_s{k}"] = a[2 * b], a[2 * b + 1]
                maps[b][f"gxi_s{k}"] = g[b]

        # ---- completeness of the default passes
        with torch.no_grad():
            zx = logits_all[idx]
            zb = F.forward_logits(model, torch.tensor(bm, device=device)).cpu().numpy()
            zn = {s: F.forward_logits(model, torch.tensor(noisy[s], device=device)).cpu().numpy() for s in F.SNR_DB}

        for b, i in enumerate(idx):
            pos = c0 + b
            eid = int(ids[i])
            d = dels[i]
            cm = F.cell_mask(d.mask, d.boundaries)
            sizes = F.type_sizes(cm)
            valid = np.broadcast_to(sizes > 0, (12, F.N_TYPES))
            m = maps[b]
            att = {"dig": m["ig_pred"] - m["ig_ru"], "ig_pred": m["ig_pred"], "ig_ru": m["ig_ru"], "gxi": m["gxi"],
                   "amp": np.abs(x_np[b] - bm[b]), "dig_conf": m["ig_pred"] - m["ig_conf"],
                   "dig_zero": m["ig_pred_zero"] - m["ig_ru_zero"], "dig_blur": m["ig_pred_blur"] - m["ig_ru_blur"],
                   "ig_pred_zero": m["ig_pred_zero"], "ig_pred_blur": m["ig_pred_blur"],
                   "amp_zero": np.abs(x_np[b]), "amp_blur": np.abs(x_np[b] - bb[b])}
            for s in F.SNR_DB:
                xn = noisy[s][b]
                att[f"dig_snr{s:g}"] = m[f"ig_pred_snr{s:g}"] - m[f"ig_ru_snr{s:g}"]
                att[f"ig_pred_snr{s:g}"] = m[f"ig_pred_snr{s:g}"]
                att[f"gxi_snr{s:g}"] = m[f"gxi_snr{s:g}"]
                att[f"amp_snr{s:g}"] = np.abs(xn - F.channel_mean(xn))
            for k in range(1, len(rand_models) + 1):
                att[f"dig_s{k}"] = m[f"ig_pred_s{k}"] - m[f"ig_ru_s{k}"]
                att[f"ig_pred_s{k}"] = m[f"ig_pred_s{k}"]
                att[f"gxi_s{k}"] = m[f"gxi_s{k}"]
            for key, a in att.items():
                put(f"cells_signed/{key}", pos, F.cell_sums(a, cm).astype(np.float32))
                put(f"cells_abs/{key}", pos, F.cell_sums(np.abs(a), cm).astype(np.float32))
            pos_part = F.cell_sums(np.clip(att["dig"], 0, None), cm)
            put("cells_pospart/dig", pos, pos_part.astype(np.float32))
            put("type_sizes", pos, sizes)
            put("cell_mask", pos, cm.astype(np.int8))

            # ---- deletion / insertion curves
            scores = {"dig": F.cell_sums(att["dig"], cm), "dig_pos": pos_part, "ig_pred": F.cell_sums(att["ig_pred"], cm),
                      "gxi": F.cell_sums(att["gxi"], cm), "amp": F.cell_sums(att["amp"], cm),
                      "dig_conf": F.cell_sums(att["dig_conf"], cm)}
            orders = {k: F.cell_order(v, valid) for k, v in scores.items()}
            for j in range(F.N_RANDOM):
                orders[f"rand{j}"] = F.random_order(valid, np.random.default_rng([args.seed, eid, 100 + j]))
            masks_t = cell_masks_tensor(cm, device, T)
            xt = torch.tensor(x_np[b], device=device)
            repl = {"mean": torch.tensor(bm[b], device=device), "blur": torch.tensor(bb[b], device=device)}
            cell_size = np.tile(sizes, 12).astype(np.float64)        # flat id = lead * 7 + type
            K = int(valid.sum())
            curves = np.full((len(CURVE_METHODS), len(REPLACEMENTS), len(MODES), MAX_CELLS + 1, NUM_CLASSES), np.nan,
                             np.float32)
            xfrac = np.full((len(CURVE_METHODS), MAX_CELLS + 1), np.nan, np.float32)
            batch = []
            for mi, meth in enumerate(CURVE_METHODS):
                o = orders[meth]
                assert len(o) == K
                xfrac[mi, :K + 1] = np.concatenate([[0.0], np.cumsum(cell_size[o])]) / (12 * T)
                for ri, rp in enumerate(REPLACEMENTS):
                    for di, mode in enumerate(MODES):
                        batch.append(((mi, ri, di), F.curve_inputs(xt, repl[rp], masks_t, o, mode)))
            zl = F.forward_logits(model, torch.cat([t for _, t in batch])).cpu().numpy()
            off = 0
            for (mi, ri, di), t in batch:
                curves[mi, ri, di, :K + 1] = zl[off:off + len(t)]
                off += len(t)
            put("curves", pos, curves)
            put("xfrac", pos, xfrac)

            noisy_pred = {f"{s:g}": CLASS_NAMES[int(np.argmax(cal.probs(zn[s][b:b + 1])[0]))] for s in F.SNR_DB}
            dpred = zx[b, pred[b]] - zb[b, pred[b]]
            dru = zx[b, ru[b]] - zb[b, ru[b]]
            gap = lambda a, df: abs(float(a.sum()) - df) / max(abs(df), 1e-12)
            rows.append({
                "ecg_id": eid, "labels": sorted(recs[i]["labels"], key=CLASS_NAMES.index),
                "quality": str(quality[i]), "quality_reasons": list(d.quality_reasons),
                "pred": CLASS_NAMES[pred[b]], "runner_up": CLASS_NAMES[ru[b]], "confusable": CLASS_NAMES[conf[b]],
                "probs": probs_all[i].tolist(), "logits": zx[b].tolist(), "n_cells": K,
                "type_sizes": sizes.tolist(), "noisy_pred": noisy_pred,
                "completeness": {"pred_rel_gap": gap(m["ig_pred"], dpred), "ru_rel_gap": gap(m["ig_ru"], dru),
                                 "dig_rel_gap": gap(att["dig"], dpred - dru),
                                 "delta_logit_pred": float(dpred), "delta_logit_ru": float(dru)},
            })
        if device.type == "cuda":
            torch.cuda.synchronize()
        chunk_times.append((B, time.perf_counter() - tc))
        done = c0 + B
        el = time.perf_counter() - t_records
        print(f"  {done}/{len(chosen)} records, {el:.0f} s ({el / done:.2f} s/record, "
              f"ETA {(len(chosen) - done) * el / done:.0f} s)", flush=True)

    secs = time.perf_counter() - t_records
    np.savez_compressed(os.path.join(out_dir, "raw.npz"), ecg_ids=np.array([r["ecg_id"] for r in rows]),
                        **{k: np.stack(v) for k, v in arrays.items()})
    meta = {"fold": args.fold, "n_records": len(rows), "subset": {k: v for k, v in subset.items() if k != "records"},
            "curve_methods": CURVE_METHODS, "replacements": REPLACEMENTS, "modes": MODES,
            "cell_types": F.CELL_TYPES, "snr_db": list(F.SNR_DB), "cascade": F.CASCADE, "confusable": F.CONFUSABLE,
            "ig_steps": IG_STEPS, "blur_sigma_samples": F.BLUR_SIGMA, "rr_gap_factor": F.RR_GAP_FACTOR,
            "fold_runner_up_prob": {"all": p_ru_all.tolist(), "pred": [CLASS_NAMES[c] for c in pred_all]},
            "timing": {"prep_s": t_prep, "records_s": secs, "s_per_record": secs / max(len(rows), 1),
                       "chunks": chunk_times, "device": str(device),
                       "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
            "checkpoint": args.checkpoint, "checkpoint_sha256": file_sha256(args.checkpoint),
            "calibration_sha256": file_sha256(calibration_path_for(args.checkpoint)), "frozen_entry": frozen,
            "protocol_sha256": file_sha256(PROTOCOL) if os.path.exists(PROTOCOL) else None,
            "git": git, "args": vars(args), "command": " ".join(sys.argv), "config_1d": config_snapshot(),
            "records": rows}
    with open(os.path.join(out_dir, "records.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"done: {len(rows)} records in {secs:.0f} s ({secs / max(len(rows), 1):.2f} s/record) -> {out_dir}")

    from src_ecg_1d.evaluation.faithfulness_report import analyze
    analyze(out_dir)


if __name__ == "__main__":
    main()
