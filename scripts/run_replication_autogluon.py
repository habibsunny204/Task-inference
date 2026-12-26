"""Prepare the first-run input or refit AutoGluon on the verified evaluation folds."""
import argparse
import gc
import importlib.metadata as md
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from replication_data import DATA, ROOT, WORK, manifest, require, sha

sys.path.append(str(ROOT / "colab/task_inference_e2e"))
import e2e_lib as ag

VERSION = "1.6.3"
LIMIT = 60
PRESET = "medium_quality"
METRICS = ["rmse", "mae", "exact_acc", "qwk"]


def fit(X, y, folds, task, fold, seconds=LIMIT):
    from autogluon.tabular import TabularPredictor
    tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    spec, hp, decision = ag.ag_spec(task)
    label = "__target__"
    labels = y.astype(np.int64) if spec["problem_type"] == "multiclass" else y
    train = X.iloc[tr].assign(**{label: labels[tr]})
    test = X.iloc[te]
    kw = dict(presets=PRESET, time_limit=seconds, num_cpus=2, num_gpus=0)
    if hp:
        kw["hyperparameters"] = hp
    with tempfile.TemporaryDirectory(prefix="tia_fit_") as tmp:
        model = TabularPredictor(label=label, path=str(Path(tmp) / "model"), verbosity=0, **spec)
        model.fit(train, **kw)
        native = model.predict(test).to_numpy(dtype=float)
        pred = native
        if decision == "median":
            probs = model.predict_proba(test)
            pred = ag.decisions_from_proba(probs.to_numpy(), probs.columns)["median"]
        if task == "COUNT_REGRESSION":
            pred = np.clip(native, 0, None)
        def metrics(p):
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite predictions")
            values = ag.compute_metrics(y[te], p, np.unique(y[tr]), 30)
            return {k: float(v) if np.isfinite(v) else None for k, v in values.items()}
        result = dict(metrics=metrics(pred), n_train=len(tr), n_test=len(te),
                      model_best=str(model.model_best), decision=decision)
        if task == "ORDINAL":
            result["argmax"] = metrics(native)
        return result


def prepare(rows, data, folder):
    from prepare_replication import inspect, folds

    folder.mkdir(parents=True, exist_ok=True)
    sources = {r["instance_id"]: r for r in manifest() if r["eligibility"] == "eligible"}
    require(set(sources) == {r["id"] for r in rows}, "Eligible IDs")
    for r in rows:
        i = r["id"]
        meta = sources[i]
        df, y, _ = inspect(data, meta)
        _, assignment = folds(i, df)
        X = df.drop(columns=[meta["target"]]).reset_index(drop=True).copy()
        require(not {"__target__", "__fold__"}.intersection(X.columns), i)
        X["__target__"], X["__fold__"] = y, assignment
        raw = X.to_parquet(index=False, compression="zstd", engine="pyarrow")
        require(sha(raw) == r["sha256"], "Parquet bytes differ for " + i + ". Use the HGB environment.")
        (folder / (i + ".parquet")).write_bytes(raw)


def load(folder, r):
    raw = (folder / (r["id"] + ".parquet")).read_bytes()
    require(sha(raw) == r["sha256"], r["id"])
    X = pd.read_parquet(io.BytesIO(raw))
    y = X.pop("__target__").to_numpy(dtype=float)
    labels = X.pop("__fold__").to_numpy()
    require(len(X) == r["n"] and ag.tasks_for(y) == r["tasks"] and
            [int((labels == j).sum()) for j in (3, 4)] == r["test_sizes"], r["id"])
    return X, y, labels


def execute(rows, args):
    require(md.version("autogluon.tabular") == VERSION, "AutoGluon version")
    # Fail on missing dependencies before recording any failed fits.
    import autogluon.tabular, catboost, lightgbm, xgboost  # noqa: F401

    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        i = row["id"]
        if args.shard and args.shard != row["shard"]:
            continue
        data = load(args.inputs, row)
        for task in row["tasks"]:
            for j in (3, 4):
                path = args.out / f"{i}_{task}_{j}.json"
                if path.exists():
                    continue
                rec = dict(instance_id=i, engine="ag", task=task, arm="ag_" + task.lower(), fold=j)
                try:
                    result = fit(*data, task, j)
                    rec.update(status="ok", **{m: result["metrics"][m] for m in METRICS})
                except Exception as exc:
                    rec.update(status=type(exc).__name__, **dict.fromkeys(METRICS))
                    print(i, task, j, exc, file=sys.stderr)
                temp = path.with_suffix(".part")
                temp.write_text(json.dumps(rec, allow_nan=False), encoding="utf-8")
                temp.replace(path)
                print(i, task, j, rec["status"], flush=True)
                gc.collect()


def collect(rows, out):
    runs = []
    for row in rows:
        for t in row["tasks"]:
            for j in (3, 4):
                i = row["id"]
                rec = json.loads((out / f"{i}_{t}_{j}.json").read_bytes())
                require((rec["instance_id"], rec["task"], rec["fold"], rec["engine"], rec["arm"])
                        == (i, t, j, "ag", "ag_" + t.lower()), i)
                runs.append(rec)
    require(len(runs) == 970 and any(r["status"] == "ok" for r in runs), "Check training environment")
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    print("Recorded 970 attempts,", sum(r["status"] != "ok" for r in runs), "failures")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "check", "fit", "collect"])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--inputs", type=Path, default=WORK / "ag_inputs")
    ap.add_argument("--out", type=Path, default=WORK / "ag")
    ap.add_argument("--shard", type=int, choices=range(1, 5))
    args = ap.parse_args()
    rows = json.loads((ROOT / "benchmark/replication/ag_inputs.json").read_bytes())
    require(len(rows) == 137 and sum(len(r["tasks"]) * 2 for r in rows) == 970, "Plan")
    if args.mode == "prepare":
        prepare(rows, args.data, args.inputs)
    if args.mode in ("prepare", "check"):
        for r in rows:
            load(args.inputs, r)
        print("Verified 137 AutoGluon inputs and 970 planned fits")
    if args.mode == "fit":
        execute(rows, args)
    if args.mode == "collect" or (args.mode == "fit" and not args.shard):
        collect(rows, args.out)


if __name__ == "__main__":
    main()
