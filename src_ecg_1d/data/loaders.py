# src_ecg_1d/data/loaders.py
#
# Data loading utilities for the PTB-XL ECG dataset.
#
# PTB-XL is a large publicly available ECG dataset containing 21,837 clinical
# 12-lead ECG recordings from 18,885 patients. Each recording is labeled with
# one or more diagnostic codes from the SCP-ECG standard.
#
# Reference: Wagner et al. (2020) PTB-XL, a large publicly available
#            electrocardiography dataset, Scientific Data.

import os
import ast
import wfdb
import numpy as np
import pandas as pd


class PTBXLECGLoader:
    """Loader for raw PTB-XL ECG signals and metadata.

    Handles:
    - Reading ptbxl_database.csv and scp_statements.csv
    - Filtering records to those with a known diagnostic superclass
    - Loading raw waveforms using wfdb
    - Returning signals in (channels, time) format

    Supported sampling rates: 100 Hz (lr files) or 500 Hz (hr files).

    Example usage:
        loader = PTBXLECGLoader("data/raw/ptb-xl/...", sampling_rate=100)
        records = loader.get_records()
        ecg = loader.load_ecg(records[0]["record_path"])
        # ecg.shape → (12, 1000)  at 100 Hz
    """

    def __init__(
        self,
        data_root: str,
        sampling_rate: int = 100,
        leads: str = "all",
    ):
        """
        Args:
            data_root: path to the extracted PTB-XL dataset directory
                (the one containing ptbxl_database.csv)
            sampling_rate: 100 for lr records, 500 for hr records
            leads: "all" (12 leads) or "single" (Lead I only)
        """
        self.data_root = data_root
        self.sampling_rate = sampling_rate
        self.leads = leads

        self._load_metadata()
        self._load_scp_statements()

    def _load_metadata(self):
        csv_path = os.path.join(self.data_root, "ptbxl_database.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing ptbxl_database.csv at {csv_path}")

        self.meta_df = pd.read_csv(csv_path)
        self.meta_df["scp_codes"] = self.meta_df["scp_codes"].apply(ast.literal_eval)

    def _load_scp_statements(self):
        scp_path = os.path.join(self.data_root, "scp_statements.csv")
        if not os.path.exists(scp_path):
            raise FileNotFoundError(f"Missing scp_statements.csv at {scp_path}")

        scp_df = pd.read_csv(scp_path)

        # Keep only codes that map to one of the 5 diagnostic superclasses
        scp_df = scp_df[scp_df["diagnostic"] == 1]

        # Maps SCP code string → diagnostic superclass string
        # e.g. "NORM" → "NORM", "STACH" → "STTC"
        self.scp_to_diag = dict(
            zip(scp_df["Unnamed: 0"], scp_df["diagnostic_class"])
        )

    def get_records(self):
        """Return a list of records with resolved file paths and labels.

        Each record dict contains:
            "ecg_id":      integer from ptbxl_database.csv
            "record_path": absolute path passed to wfdb.rdsamp (no extension)
            "label":       diagnostic superclass string (e.g. "NORM", "MI") —
                           legacy single-label field (first matching code),
                           kept for scripts/displays that want one label.
            "labels":      set of ALL diagnostic superclass strings present
                           on the record (e.g. {"MI", "STTC"}) — the
                           multi-label ground truth used for training.
            "strat_fold":  int, PTB-XL's patient-level stratified fold (1-10).
                           Standard protocol: folds 1-8 train, 9 val, 10 test.
            "fs":          sampling rate (Hz)
            "sex":         "male" | "female" | None (PTB-XL: 0 = male, 1 = female)
            "age":         float years or None (PTB-XL codes age > 89 as 300;
                           kept as stored)

        Records with no mappable diagnostic class are silently skipped.
        """
        records = []

        for _, row in self.meta_df.iterrows():
            diag_classes = self._extract_all_diagnostic_classes(row["scp_codes"])
            if not diag_classes:
                continue

            diag_class = self._extract_diagnostic_class(row["scp_codes"])
            record_path = self._resolve_record_path(row)
            records.append({
                "ecg_id": row["ecg_id"],
                "record_path": record_path,
                "label": diag_class,
                "labels": diag_classes,
                "strat_fold": int(row["strat_fold"]),
                "fs": self.sampling_rate,
                "sex": {0: "male", 1: "female"}.get(int(row["sex"])) if "sex" in row and row["sex"] == row["sex"] else None,
                "age": float(row["age"]) if "age" in row and row["age"] == row["age"] else None,
            })

        return records

    def load_ecg(self, record_path: str) -> np.ndarray:
        """Load a single ECG recording from disk.

        Args:
            record_path: path without extension (passed to wfdb.rdsamp)

        Returns:
            signal: float32 array of shape (channels, time)
                    e.g. (12, 1000) for 12-lead at 100 Hz
        """
        signal, _ = wfdb.rdsamp(record_path)

        # wfdb returns (time, channels) — transpose to (channels, time)
        signal = signal.T

        if self.leads == "single":
            signal = signal[:1, :]  # Lead I only

        return signal.astype(np.float32)

    def _resolve_record_path(self, row) -> str:
        if self.sampling_rate == 100:
            base_path = row["filename_lr"]
        elif self.sampling_rate == 500:
            base_path = row["filename_hr"]
        else:
            raise ValueError("sampling_rate must be 100 or 500")

        return os.path.join(self.data_root, base_path)

    def _extract_diagnostic_class(self, scp_codes: dict):
        """Return the first diagnostic superclass found in the scp_codes dict.

        Legacy single-label resolution — takes the first matching code, no
        confidence weighting. Kept for scripts/displays that want one label
        per record. Training uses _extract_all_diagnostic_classes instead,
        since ~20% of PTB-XL records carry multiple superclass diagnoses.

        Returns None if no diagnostic class can be determined.
        """
        for code in scp_codes.keys():
            if code in self.scp_to_diag:
                return self.scp_to_diag[code]
        return None

    def _extract_all_diagnostic_classes(self, scp_codes: dict) -> set:
        """Return the set of all diagnostic superclasses present in scp_codes.

        Unlike _extract_diagnostic_class, which stops at the first match,
        this collects every unique superclass mapped from the record's SCP
        codes. Used to build the multi-hot training label.
        """
        classes = set()
        for code in scp_codes.keys():
            if code in self.scp_to_diag:
                classes.add(self.scp_to_diag[code])
        return classes
