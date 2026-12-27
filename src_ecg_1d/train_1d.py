# src_ecg_1d/train_1d.py
#
# Main training entry point for the 1D ECG signal classification pipeline.
#
# Architecture: 12-lead ECG → sliding windows → CNN backbone (residual + ECA)
#               → Transformer encoder → mean pool → linear classifier
#
# Run from the repository root:
#   python -m src_ecg_1d.train_1d --run-name <name> --seed 42
#
# Outputs (never touches checkpoints/best_model.pt):
#   checkpoints/term/<run_name>/best.pt   best val macro-AUROC so far
#   checkpoints/term/<run_name>/last.pt   most recent epoch
#   results_term/train/<run_name>/run_config.json  args + config + git commit
#   results_term/train/<run_name>/metrics.csv      one row per epoch (loss, macro +
#                                                   per-class AUROC and F1@0.5)
#   results_term/train/<run_name>/summary.json     best epoch + metrics
#
# Model selection and early stopping use val (fold 9) macro-AUROC, which does
# not depend on a decision threshold; macro-F1 at 0.5 is logged alongside.

import argparse
import datetime
import json
import os
import random
import time

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from configs.config_1d import (
    DATA_ROOT,
    SAMPLING_RATE,
    WINDOW_SIZE,
    STRIDE,
    LABEL_ENCODER,
    CLASS_NAMES,
    NUM_CLASSES,
    IN_CHANNELS,
    EMBED_DIM,
    TRANSFORMER_DEPTH,
    TRANSFORMER_HEADS,
    DROPOUT,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    NUM_WORKERS,
    RANDOM_SEED,
    EARLY_STOPPING_PATIENCE,
    TERM_CHECKPOINT_DIR,
    AUG_AMPLITUDE_SCALE_RANGE,
    AUG_AMPLITUDE_SCALE_P,
    AUG_GAUSSIAN_NOISE_STD,
    AUG_GAUSSIAN_NOISE_P,
    AUG_BASELINE_WANDER_MAX_AMP,
    AUG_BASELINE_WANDER_P,
    AUG_TIME_SHIFT_MAX,
    AUG_TIME_SHIFT_P,
)
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.training.trainer_1d import Trainer1D
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.data.dataset_1d import ECGWindowDataset
from src_ecg_1d.utils.checkpoints import save_model_checkpoint
from src_ecg_1d.utils.run_logging import require_clean_tree, save_run_config
from src_ecg_1d.data.transforms_1d import (
    Compose,
    AmplitudeScaling,
    GaussianNoise,
    BaselineWander,
    TimeShift,
)


def set_seed(seed: int):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_by_strat_fold(records):
    """Split records using PTB-XL's patient-level strat_fold column.

    strat_fold (1-10) is a stratified, patient-level split provided by the
    PTB-XL authors — using it (instead of a random per-record shuffle)
    guarantees no patient's records leak across train/val/test.

    Standard PTB-XL protocol: folds 1-8 train, fold 9 val, fold 10 test.

    Args:
        records: list of record dicts from PTBXLECGLoader.get_records()
            (must contain a "strat_fold" key)

    Returns:
        train_records, val_records, test_records
    """
    train_records = [r for r in records if r["strat_fold"] <= 8]
    val_records = [r for r in records if r["strat_fold"] == 9]
    test_records = [r for r in records if r["strat_fold"] == 10]

    return train_records, val_records, test_records


def compute_pos_weights(dataset, num_classes: int, device):
    """Compute positive class weights for BCEWithLogitsLoss.

    pos_weight[c] = num_negative_samples[c] / num_positive_samples[c]

    This upweights the loss on positive examples for rare classes (e.g.
    HYP), counteracting PTB-XL's class imbalance.

    Args:
        dataset: ECGWindowDataset (labels are multi-hot float tensors)
        num_classes: total number of classes
        device: torch device to place the weight tensor on

    Returns:
        pos_weights: FloatTensor of shape (num_classes,)
    """
    all_labels = torch.stack([label for _, label in dataset.samples])  # (N, num_classes)

    pos_counts = all_labels.sum(dim=0)
    neg_counts = len(dataset) - pos_counts
    pos_weights = neg_counts / (pos_counts + 1e-8)

    return pos_weights.to(device)


RESULTS_TERM_DIR = os.path.join("results_term", "train")

# Threshold-free, so the chosen epoch does not depend on the 0.5 cut-off
# that Prompt 2 later replaces with tuned per-class thresholds.
SELECTION_METRIC = "val_macro_auroc"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the 1-D CNN-ECA-Transformer on PTB-XL folds 1-8.")
    p.add_argument("--run-name", default=None,
                   help="sub-folder name under checkpoints/term/ and results_term/train/ "
                        "(default: <YYYYmmdd-HHMMSS>_seed<seed>)")
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    p.add_argument("--allow-dirty", action="store_true",
                   help="development only: allow uncommitted changes (results must not be reported)")
    p.add_argument("--max-train-records", type=int, default=None,
                   help="debug only: use the first N fold-1..8 records")
    p.add_argument("--max-val-records", type=int, default=None,
                   help="debug only: use the first N fold-9 records")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    git_at_start = require_clean_tree(args.allow_dirty, "training")
    run_name = args.run_name or f"{datetime.datetime.now():%Y%m%d-%H%M%S}_seed{args.seed}"
    ckpt_dir = os.path.join(TERM_CHECKPOINT_DIR, run_name)
    out_dir = os.path.join(RESULTS_TERM_DIR, run_name)
    for d in (ckpt_dir, out_dir):
        if os.path.exists(d) and os.listdir(d):
            raise SystemExit(f"[ERROR] {d} already exists and is not empty; pick another --run-name.")
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")

    set_seed(args.seed)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Run: {run_name} | Device: {DEVICE} | Seed: {args.seed}")
    print(f"[INFO] Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr} | Workers: {args.num_workers}")
    print(f"[INFO] Checkpoints -> {ckpt_dir}/ | Results -> {out_dir}/")

    # ------------------------------------------------------------------
    # Data loading and patient-level split (strat_fold 1-8 / 9 / 10)
    # ------------------------------------------------------------------
    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    all_records = loader.get_records()

    train_records, val_records, test_records = split_by_strat_fold(all_records)
    if args.max_train_records:
        train_records = train_records[: args.max_train_records]
    if args.max_val_records:
        val_records = val_records[: args.max_val_records]
    del test_records   # fold 10 is never loaded during training
    print(
        f"[DATA] Train records: {len(train_records)} (folds 1-8) | "
        f"Val records: {len(val_records)} (fold 9) | fold 10 not loaded"
    )

    # Training augmentation pipeline
    # Applied to train windows only — val receives no augmentation.
    train_transform = Compose([
        AmplitudeScaling(scale_range=AUG_AMPLITUDE_SCALE_RANGE, p=AUG_AMPLITUDE_SCALE_P),
        GaussianNoise(std=AUG_GAUSSIAN_NOISE_STD, p=AUG_GAUSSIAN_NOISE_P),
        BaselineWander(max_amplitude=AUG_BASELINE_WANDER_MAX_AMP, p=AUG_BASELINE_WANDER_P),
        TimeShift(max_shift=AUG_TIME_SHIFT_MAX, p=AUG_TIME_SHIFT_P),
    ])

    t0 = time.perf_counter()
    train_dataset = ECGWindowDataset(
        records=train_records,
        loader=loader,
        window_size=WINDOW_SIZE,
        stride=STRIDE,
        transform=train_transform,
        label_encoder=LABEL_ENCODER,
    )
    val_dataset = ECGWindowDataset(
        records=val_records,
        loader=loader,
        window_size=WINDOW_SIZE,
        stride=STRIDE,
        transform=None,   # no augmentation on val
        label_encoder=LABEL_ENCODER,
    )
    print(f"[DATA] Train windows: {len(train_dataset)} | Val windows: {len(val_dataset)} "
          f"| loaded in {time.perf_counter() - t0:.0f}s")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(args.seed),   # reproducible shuffling + worker seeds
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    # ------------------------------------------------------------------
    # Pos weights for BCEWithLogitsLoss (computed from training set only)
    # ------------------------------------------------------------------
    pos_weights = compute_pos_weights(train_dataset, NUM_CLASSES, DEVICE)
    print(f"[INFO] Pos weights: {[f'{w:.3f}' for w in pos_weights.tolist()]}")

    # ------------------------------------------------------------------
    # Model, optimizer, scheduler
    # ------------------------------------------------------------------
    model = ECGClassifier1D(
        num_classes=NUM_CLASSES,
        in_channels=IN_CHANNELS,
        embed_dim=EMBED_DIM,
        transformer_depth=TRANSFORMER_DEPTH,
        transformer_heads=TRANSFORMER_HEADS,
        dropout=DROPOUT,
    )
    model.to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    trainer = Trainer1D(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        num_classes=NUM_CLASSES,
        pos_weights=pos_weights,
    )

    run_config = save_run_config(out_dir, vars(args), extra={
        "run_name": run_name,
        "split": "train strat_fold 1-8, select on fold 9, fold 10 untouched",
        "n_train_records": len(train_records),
        "n_val_records": len(val_records),
        "n_train_windows": len(train_dataset),
        "n_val_windows": len(val_dataset),
        "pos_weights": pos_weights.tolist(),
        "device": str(DEVICE),
        "selection_metric": SELECTION_METRIC,
        "git_at_start": git_at_start,
    })
    ckpt_meta_base = {
        "run_name": run_name,
        "seed": args.seed,
        "git": git_at_start,
        "split": run_config["split"],
        "selection_metric": SELECTION_METRIC,
        "results_dir": out_dir,
    }

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_score, best_epoch, best_row = -1.0, None, None
    epochs_without_improvement = 0
    history = []
    csv_path = os.path.join(out_dir, "metrics.csv")

    for epoch in range(1, args.epochs + 1):
        print(f"\n[Epoch {epoch}/{args.epochs}]")
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        lr = optimizer.param_groups[0]["lr"]
        t_epoch = time.perf_counter()
        train_metrics = trainer.train_epoch(train_loader)
        t_train = time.perf_counter() - t_epoch
        val_metrics = trainer.validate(val_loader)
        t_total = time.perf_counter() - t_epoch

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_auroc": val_metrics["macro_auroc"],
            "val_macro_f1": val_metrics["macro_f1"],
            **{f"val_auroc_{c}": v for c, v in zip(CLASS_NAMES, val_metrics["auroc_per_class"])},
            **{f"val_f1_{c}": v for c, v in zip(CLASS_NAMES, val_metrics["f1_per_class"])},
            "train_seconds": round(t_train, 1),
            "epoch_seconds": round(t_total, 1),
            "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20) if DEVICE.type == "cuda" else None,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(csv_path, index=False)   # rewrite every epoch: survives a crash

        print(f"  Train  | Loss: {row['train_loss']:.4f}  Acc: {row['train_accuracy']:.4f}")
        print(f"  Val    | Loss: {row['val_loss']:.4f}  Acc: {row['val_accuracy']:.4f}"
              f"  Macro-AUROC: {row['val_macro_auroc']:.4f}  Macro-F1@0.5: {row['val_macro_f1']:.4f}  | {t_total:.0f}s")

        meta = dict(ckpt_meta_base, epoch=epoch, val_macro_auroc=row["val_macro_auroc"],
                    val_macro_f1=row["val_macro_f1"], val_loss=row["val_loss"])
        save_model_checkpoint(last_path, model.state_dict(), meta)

        if row[SELECTION_METRIC] > best_score:
            best_score, best_epoch, best_row = row[SELECTION_METRIC], epoch, row
            epochs_without_improvement = 0
            save_model_checkpoint(best_path, model.state_dict(), meta)
            print(f"  [Saved] New best model -> {best_path} (Macro-AUROC = {best_score:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"\n[EARLY STOPPING] Val Macro-AUROC has not improved for "
                      f"{args.patience} epochs. Stopping at epoch {epoch}.")
                break

    summary = {"run_name": run_name, "seed": args.seed, "selection_metric": SELECTION_METRIC,
               "best_epoch": best_epoch, "best_val_macro_auroc": best_score,
               "val_macro_f1_at_best_epoch": best_row["val_macro_f1"],
               "best_epoch_metrics": best_row,
               "epochs_run": len(history), "best_checkpoint": best_path}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Done] Best validation Macro-AUROC: {best_score:.4f} (epoch {best_epoch}); "
          f"Macro-F1@0.5 at that epoch: {best_row['val_macro_f1']:.4f}")
    print(f"[Done] Best checkpoint: {best_path}")
    print(f"[Done] Metrics: {csv_path}")


if __name__ == "__main__":
    main()
