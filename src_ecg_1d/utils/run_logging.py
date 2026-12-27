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


RESULTS_PREFIXES = ("results_term/",)


def git_info() -> dict:
    def _git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = _git("status", "--porcelain", "--untracked-files=no")
    # porcelain lines are "XY path" (or "R  old -> new"); _git() strips the
    # output, which eats the first line's leading space, so split, don't slice
    changed = [] if not status else [line.split(None, 1)[1].split(" -> ")[-1]
                                     for line in status.splitlines() if line.strip()]
    # Outputs of experiment scripts are not code: a run rewriting a tracked
    # results file must not make the NEXT run look dirty. Inputs that matter
    # (code, configs, calibration.json next to checkpoints) still count.
    code = [p for p in changed if not p.startswith(RESULTS_PREFIXES)]
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(code),
        "dirty_paths": code,
        "uncommitted_results": [p for p in changed if p.startswith(RESULTS_PREFIXES)],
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


class DirtyTreeError(RuntimeError):
    """A reportable run was started with uncommitted changes to tracked files."""


def require_clean_tree(allow_dirty: bool = False, what: str = "this run") -> dict:
    """Refuse to start a reportable run from a dirty working tree.

    Numbers we report must be reproducible from a commit, so tracked files
    must have no uncommitted changes. Untracked files and changes under
    results_term/ (outputs of earlier runs) are not counted. allow_dirty=True only for development runs; the returned git
    info (stored in the run's provenance) then has dirty=True.
    """
    info = git_info()
    if info["dirty"] and not allow_dirty:
        raise DirtyTreeError(
            f"Refusing to start {what}: tracked files have uncommitted changes "
            f"(HEAD {str(info['commit'])[:7]}): {info['dirty_paths']}. Commit first, or pass --allow-dirty "
            "for a development run whose numbers will not be reported."
        )
    if info["dirty"]:
        print(f"[WARN] {what}: working tree is DIRTY; numbers from this run must not be reported.")
    return info
