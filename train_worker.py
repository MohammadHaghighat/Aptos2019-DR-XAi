"""
train_worker.py - trains a list of (backbone, task, fold) runs on ONE GPU.

kaggle_full_pipeline.ipynb starts one worker per GPU (CUDA_VISIBLE_DEVICES) so
Kaggle's "GPU T4 x2" trains two folds at the same time. After every run the
best checkpoint is evaluated on the held-out test set and the metrics are
printed and saved as test__<backbone>__<task>__fold<k>.json.

Runs whose oof file already exists are skipped (resume). A run is not started
if it would probably end after --deadline (unix time).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import dr_utils as U

warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")


def log(msg):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help='JSON list of [backbone, task, fold]')
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--overrides", default="{}")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    data, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = U.attach_paths(pd.read_csv(data / "aptos_folds.csv"), data / "aptos")
    test = df[df.split == "test"].reset_index(drop=True)
    device = U.get_device()
    runs = json.loads(a.runs)
    overrides = json.loads(a.overrides)
    durations = {}

    for i, (bb, task, fold) in enumerate(runs):
        tag = f"{bb}__{task}__fold{fold}"
        oof_file = out / f"oof__{tag}.csv"
        if oof_file.exists():
            log(f"[skip] {tag} already trained")
            continue
        all_d = [d for v in durations.values() for d in v]
        est = float(np.mean(durations.get(bb) or all_d or [0]))
        if time.time() + est > a.deadline:
            log(f"!!! time budget reached - not starting {len(runs) - i} remaining runs: {runs[i:]}")
            break

        t0 = time.time()
        cfg = U.TrainConfig.make(bb, task, epochs=a.epochs, debug=a.debug, **overrides)
        oof, hist = U.train_fold(cfg, df, fold, out, device, log=log)
        oof.to_csv(oof_file, index=False)
        json.dump(hist, open(out / f"hist__{tag}.json", "w"), indent=1)

        row, preds = U.test_run(out / U.ckpt_name(bb, task, fold), test, oof, device)
        row["minutes"] = round((time.time() - t0) / 60, 1)
        json.dump(row, open(out / f"test__{tag}.json", "w"), indent=1)
        test[["id_code", "diagnosis"]].assign(pred=preds).to_csv(out / f"testpred__{tag}.csv", index=False)
        durations.setdefault(bb, []).append(time.time() - t0)
        log(U.format_test_row(row) + f"  [{row['minutes']} min]")

    log("worker finished")


if __name__ == "__main__":
    main()
