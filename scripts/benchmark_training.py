# scripts/benchmark_training.py
#
# Estimate the cost of one training epoch on this machine before launching a
# full run: record loading time, host RAM for the in-memory dataset, GPU
# throughput and peak GPU memory per batch size / num_workers setting.
# Uses only fold-1..8 records (training data). Takes ~2-4 minutes.
#
#   python -m scripts.benchmark_training --seed 0

import argparse
import itertools
import json
import os
import resource
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.config_1d import (
    AUG_AMPLITUDE_SCALE_P, AUG_AMPLITUDE_SCALE_RANGE, AUG_BASELINE_WANDER_MAX_AMP,
    AUG_BASELINE_WANDER_P, AUG_GAUSSIAN_NOISE_P, AUG_GAUSSIAN_NOISE_STD,
    AUG_TIME_SHIFT_MAX, AUG_TIME_SHIFT_P, DATA_ROOT, LABEL_ENCODER, NUM_CLASSES,
    SAMPLING_RATE, STRIDE, WINDOW_SIZE, LEARNING_RATE,
)
from src_ecg_1d.data.dataset_1d import ECGWindowDataset
from src_ecg_1d.data.loaders import PTBXLECGLoader
from src_ecg_1d.data.transforms_1d import AmplitudeScaling, BaselineWander, Compose, GaussianNoise, TimeShift
from src_ecg_1d.models.ecg_model import ECGClassifier1D
from src_ecg_1d.train_1d import split_by_strat_fold
from src_ecg_1d.training.trainer_1d import Trainer1D
from src_ecg_1d.utils.run_logging import save_run_config


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-records", type=int, default=1500, help="fold 1-8 records to load")
    ap.add_argument("--batches", type=int, default=40, help="timed batches per setting")
    ap.add_argument("--batch-sizes", default="32,64,128,256")
    ap.add_argument("--workers", default="0,2,4")
    ap.add_argument("--out", default="results_term/benchmark_training")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda")
    save_run_config(args.out, vars(args))

    loader = PTBXLECGLoader(DATA_ROOT, sampling_rate=SAMPLING_RATE)
    train_recs, val_recs, _ = split_by_strat_fold(loader.get_records())
    rng = np.random.default_rng(args.seed)
    sub = [train_recs[i] for i in rng.choice(len(train_recs), args.n_records, replace=False)]

    rss0 = rss_mb(); t = time.perf_counter()
    tf = Compose([
        AmplitudeScaling(AUG_AMPLITUDE_SCALE_RANGE, AUG_AMPLITUDE_SCALE_P),
        GaussianNoise(AUG_GAUSSIAN_NOISE_STD, AUG_GAUSSIAN_NOISE_P),
        BaselineWander(AUG_BASELINE_WANDER_MAX_AMP, AUG_BASELINE_WANDER_P),
        TimeShift(AUG_TIME_SHIFT_MAX, AUG_TIME_SHIFT_P),
    ])
    ds = ECGWindowDataset(sub, loader, WINDOW_SIZE, STRIDE, transform=tf, label_encoder=LABEL_ENCODER)
    load_s = time.perf_counter() - t
    per_rec_s = load_s / len(sub)
    rss_per_rec = (rss_mb() - rss0) / len(sub)
    res = {
        "n_train_records": len(train_recs), "n_val_records": len(val_recs),
        "windows_per_record": len(ds) / len(sub),
        "load_seconds_per_record": per_rec_s,
        "est_dataset_build_minutes": per_rec_s * (len(train_recs) + len(val_recs)) / 60,
        "host_rss_mb_per_record": rss_per_rec,
        "est_dataset_host_ram_gb": rss_per_rec * (len(train_recs) + len(val_recs)) / 1024,
        "settings": [],
    }
    print(json.dumps({k: v for k, v in res.items() if k != "settings"}, indent=1), flush=True)

    model = ECGClassifier1D(num_classes=NUM_CLASSES).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    trainer = Trainer1D(model, opt, sched, dev, NUM_CLASSES, pos_weights=torch.ones(NUM_CLASSES))

    n_train_windows = len(train_recs) * res["windows_per_record"]
    for bs, nw in itertools.product(map(int, args.batch_sizes.split(",")), map(int, args.workers.split(","))):
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True,
                        persistent_workers=nw > 0, drop_last=True)
        torch.cuda.reset_peak_memory_stats()
        model.train()
        it = iter(itertools.cycle(dl))
        n_warm, done = 5, 0
        for i in range(n_warm + args.batches):
            if i == n_warm:
                torch.cuda.synchronize(); t = time.perf_counter()
            x, y = next(it)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=trainer.use_amp):
                loss = trainer.criterion(model(x), y)
            trainer.scaler.scale(loss).backward(); trainer.scaler.step(opt); trainer.scaler.update()
            done += x.size(0) if i >= n_warm else 0
        torch.cuda.synchronize(); dt = time.perf_counter() - t
        sps = done / dt
        row = {"batch_size": bs, "num_workers": nw, "samples_per_s": round(sps),
               "est_train_epoch_s": round(n_train_windows / sps, 1),
               "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
        res["settings"].append(row); print(row, flush=True)
        del dl, it

    with open(os.path.join(args.out, "benchmark.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
