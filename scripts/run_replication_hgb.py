"""Nested decision fits and held-out evaluation, with resumable per-target outputs."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import sklearn

from prepare_replication import design, folds, inspect, lib
from replication_data import DATA, ROOT, WORK, manifest, require

CONFIG = json.loads((ROOT / "colab/task_inference_nested/config.json").read_bytes())
METRICS = ["rmse", "mae", "exact_acc", "qwk"]


def train(job):
    folder, dest, r = job
    i = r["instance_id"]
    df, y, arms = inspect(folder, r)
    splits, _ = folds(i, df)
    path = dest / (i + ".csv")
    if not path.exists():
        x = lib.prep_hgb_X(df.drop(columns=[r["target"]]))
        partition = lib.splits_for("nested", splits, CONFIG) + [(j, *splits[j]) for j in (3, 4)]
        results = []
        for j, tr, te in partition:
            for arm in arms:
                predictions, _ = lib.fit_predict_hgb(arm, x.iloc[tr], y[tr], x.iloc[te], 0, 30)
                metrics = lib.compute_metrics(y[te], predictions["native"], np.unique(y[tr]), 30)
                results.append(dict(instance_id=i, engine="hgb", task=design.TASK_OF[arm],
                                    arm=arm, fold=j, status="ok", **{m: metrics[m] for m in METRICS}))
        temp = path.with_suffix(".part")
        pd.DataFrame(results).to_csv(temp, index=False)
        temp.replace(path)
    saved = pd.read_csv(path, float_precision="round_trip")
    require(saved.instance_id.eq(i).all() and saved.engine.eq("hgb").all() and saved.status.eq("ok").all()
            and len(saved) == 5 * len(arms) and set(zip(saved.arm, saved.fold)) ==
            {(a, j) for a in arms for j in range(5)}, "Invalid checkpoint " + i)
    return saved


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=WORK / "hgb")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="+", help="Optional smoke test, e.g. T005")
    args = ap.parse_args()
    require(sklearn.__version__ == CONFIG["sklearn"], "Use the HGB environment")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in manifest() if r["eligibility"] == "eligible"]
    if args.only:
        require(set(args.only) <= {r["instance_id"] for r in rows}, "Ineligible target")
        rows = [r for r in rows if r["instance_id"] in args.only]
    with ProcessPoolExecutor(args.workers) as pool:
        results = []
        for k, batch in enumerate(pool.map(train, [(args.data, args.out, r) for r in rows]), 1):
            results.append(batch)
            print(f"{k}/{len(rows)} targets", flush=True)
    if not args.only:
        runs = pd.concat(results)
        require(len(runs) == 3110, "incomplete runs")
        runs.to_csv(args.out / "runs.csv", index=False)


if __name__ == "__main__":
    main()
