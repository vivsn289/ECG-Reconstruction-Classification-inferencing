# src_ecg_1d/data/transforms_1d.py

import numpy as np
import random


class Compose:


    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, ecg):
        for t in self.transforms:
            ecg = t(ecg)
        return ecg


class AmplitudeScaling:


    def __init__(self, scale_range=(0.9, 1.1), p=0.5):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, ecg):
        if random.random() < self.p:
            scale = random.uniform(*self.scale_range)
            ecg = ecg * scale
        return ecg


class GaussianNoise:

    def __init__(self, std=0.01, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, ecg):
        if random.random() < self.p:
            noise = np.random.normal(0, self.std, size=ecg.shape)
            ecg = ecg + noise
        return ecg


class BaselineWander:


    def __init__(self, max_amplitude=0.05, p=0.3):
        self.max_amplitude = max_amplitude
        self.p = p

    def __call__(self, ecg):
        if random.random() < self.p:
            length = ecg.shape[1]
            drift = np.linspace(
                random.uniform(-self.max_amplitude, self.max_amplitude),
                random.uniform(-self.max_amplitude, self.max_amplitude),
                length,
            )
            ecg = ecg + drift
        return ecg


class TimeShift:


    def __init__(self, max_shift=50, p=0.3):
        self.max_shift = max_shift
        self.p = p

    def __call__(self, ecg):
        if random.random() < self.p:
            shift = random.randint(-self.max_shift, self.max_shift)
            ecg = np.roll(ecg, shift, axis=1)
        return ecg
