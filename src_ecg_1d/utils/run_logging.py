# src_ecg_1d/utils/run_logging.py
#
# Provenance for experiment outputs: every results folder gets a
# run_config.json with the arguments, the full configs/config_1d.py values,
# and the git commit (+ whether the working tree had uncommitted changes).

import datetime
import json
import os
import subprocess
import sys

import configs.config_1d as cfg


def git_info() -> dict:
    def _git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def config_snapshot() -> dict:
    """All UPPER_CASE values from configs/config_1d.py that JSON can hold."""
    out = {}
    for k in dir(cfg):
        if k.isupper():
            v = getattr(cfg, k)
            try:
                json.dumps(v)
                out[k] = v
            except TypeError:
                out[k] = repr(v)
    return out


def save_run_config(out_dir: str, args: dict, extra: dict = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    record = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
        "args": args,
        "git": git_info(),
        "config_1d": config_snapshot(),
    }
    if extra:
        record.update(extra)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(record, f, indent=2, default=str)
    return record
