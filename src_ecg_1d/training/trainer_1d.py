# src_ecg_1d/training/trainer_1d.py

import numpy as np
import torch
from tqdm import tqdm

from configs.config_1d import PREDICTION_THRESHOLD
from src_ecg_1d.training.metrics import (
    per_class_auroc,
    per_class_precision_recall_f1,
    subset_accuracy,
)


class Trainer1D:


    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        device,
        num_classes,
        pos_weights=None,
        use_amp=True,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = num_classes

        self.use_amp = use_amp and device.type == "cuda"

        self.criterion = torch.nn.BCEWithLogitsLoss(
            pos_weight=pos_weights.to(device) if pos_weights is not None else None
        )

        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def train_epoch(self, loader):
        self.model.train()

        total_loss = 0.0
        total_samples = 0
        correct = 0

        for x, y in tqdm(loader, desc="Train", leave=False):
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = (torch.sigmoid(logits) > PREDICTION_THRESHOLD).float()
            correct += (preds == y).all(dim=1).sum().item()

        self.scheduler.step()

        return {
            "loss": total_loss / total_samples,
            "accuracy": correct / total_samples,
        }


    @torch.no_grad()
    def validate(self, loader):
        """Window-level validation: loss, AUROC (threshold-free) and F1 at
        PREDICTION_THRESHOLD. PTB-XL records are 10 s = one 1000-sample
        window, so window level == record level here."""
        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        all_probs = []
        all_targets = []

        for x, y in tqdm(loader, desc="Val", leave=False):
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            logits = self.model(x).float()
            loss = self.criterion(logits, y)

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_probs.append(torch.sigmoid(logits).cpu())
            all_targets.append(y.cpu())

        probs = torch.cat(all_probs).numpy()
        targets = torch.cat(all_targets).numpy()

        auroc = per_class_auroc(targets, probs)
        prf = per_class_precision_recall_f1(targets, probs, PREDICTION_THRESHOLD)

        return {
            "loss": total_loss / total_samples,
            "accuracy": subset_accuracy(targets, probs, PREDICTION_THRESHOLD),
            "macro_auroc": float(np.nanmean(auroc)),
            "macro_f1": float(prf["f1"].mean()),
            "auroc_per_class": auroc.tolist(),
            "f1_per_class": prf["f1"].tolist(),
            "recall_per_class": prf["recall"].tolist(),
        }
