# src_ecg_1d/data/dataset_1d.py
#
# PyTorch Dataset that converts raw PTB-XL records into fixed-size
# ECG windows ready for the 1D classification model.

import torch
from torch.utils.data import Dataset

from src_ecg_1d.data.windowing import sliding_window


class ECGWindowDataset(Dataset):
    """Dataset of sliding-window ECG segments from PTB-XL records.

    Each ECG recording (which may be 10 seconds long) is divided into
    overlapping windows using a sliding window approach. This allows
    the model to capture temporal patterns at multiple offsets.

    All windows are held in RAM (loaded at construction time).
    For PTB-XL at 100 Hz this is manageable (~21k records × 2 windows
    each ≈ 42k windows × (12 × 1000 × 4 bytes) ≈ ~2 GB if uncompressed,
    but since we store as Python lists this is somewhat higher overhead).

    Args:
        records: list of record dicts from PTBXLECGLoader.get_records()
            (must contain a "labels" set of superclass strings — see
            PTBXLECGLoader.get_records())
        loader: PTBXLECGLoader instance for loading raw signals
        window_size: number of timesteps per window
        stride: step size between consecutive windows
        transform: optional callable applied to each window on __getitem__
            (e.g. training augmentations). Val datasets should pass None.
        label_encoder: dict mapping label string → integer class index.
            If None, labels are left as the raw "labels" set (not
            recommended for training).

    Shape semantics:
        ECG window: (channels, time) = (12, window_size)
        Label: multi-hot float32 vector of shape (num_classes,) — PTB-XL
            records can carry more than one superclass diagnosis.
    """

    def __init__(
        self,
        records,
        loader,
        window_size: int,
        stride: int,
        transform=None,
        label_encoder=None,
    ):
        self.transform = transform
        self.label_encoder = label_encoder

        # Build the flat list of (window_array, multi_hot_label) at init time
        self.samples = []
        self._build_dataset(records=records, loader=loader, window_size=window_size, stride=stride)

    def _build_dataset(self, records, loader, window_size, stride):
        num_classes = len(self.label_encoder) if self.label_encoder is not None else None

        for record in records:
            # ecg shape: (channels, total_length)
            ecg = loader.load_ecg(record["record_path"])

            # Slice into overlapping windows using the sliding window approach.
            # This is important because ECG signals have strong temporal structure
            # and different windows capture different parts of the cardiac cycle.
            windows = sliding_window(ecg, window_size=window_size, stride=stride)

            if self.label_encoder is not None:
                label = torch.zeros(num_classes, dtype=torch.float32)
                for cls_name in record["labels"]:
                    label[self.label_encoder[cls_name]] = 1.0
            else:
                label = record["labels"]

            for window in windows:
                self.samples.append((window, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # ecg_window shape: (channels, window_size) e.g. (12, 1000)
        ecg_window, label = self.samples[idx]

        if self.transform is not None:
            # Transform operates on numpy arrays; returns same shape
            ecg_window = self.transform(ecg_window)

        ecg_window = torch.tensor(ecg_window, dtype=torch.float32)

        return ecg_window, label
