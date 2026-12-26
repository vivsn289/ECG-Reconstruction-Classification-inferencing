# src_ecg_1d/data/windowing.py

import numpy as np


def sliding_window(
    ecg_signal: np.ndarray,
    window_size: int,
    stride: int,
):

    channels, total_length = ecg_signal.shape
    windows = []

    start = 0
    while start + window_size <= total_length:
        window = ecg_signal[:, start : start + window_size]
        windows.append(window)
        start += stride

    return windows
