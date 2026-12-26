"""Fetch missing tables if requested, check sources and generate row-to-fold assignments."""
import argparse
import csv
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

from replication_data import (BENCH, ROOT, DATA, WORK, description, manifest, read, require,
                              sha, source, table)

sys.path.append(str(ROOT / "colab/task_inference_nested"))
import nested_lib as lib
import run_downstream_ambiguity as design


def download(url):
    with urlopen(Request(url, headers={"User-Agent": "task-inference-replication/1"}), timeout=90) as f:
        return f.read()


def fetch(rows, folder, archive):
    """A local Zenodo archive is optional. Existing files are checked, never replaced."""
    primary = {r["instance_id"]: r for r in read(ROOT / "data/external/mltaskbench/targets.csv")
               if r["primary"] == "True"}
    todo = [r for r in rows if not source(folder, r).exists() and r["cell"] == "P"]
    if todo:
        if archive is None:
            for name in ("mltaskbench", "data", "method", "robustness"):
                sys.path.append(str(ROOT / "colab" / ("task_inference_" + name)))
            from mltaskbench_lib import HttpFile
            cfg = json.loads((ROOT / "colab/task_inference_mltaskbench/config.json").read_bytes())
            archive = HttpFile(cfg["zip_url"])
            require(archive.size == cfg["zip_size"], "Unexpected Zenodo archive size")
        with ZipFile(archive) as z:
            for r in todo:
                path = source(folder, r)
                path.parent.mkdir(parents=True, exist_ok=True)
                raw = z.read(primary[r["source_id"]]["member"])
                require(sha(raw) == r["sha256"], path.name)
                path.write_bytes(raw)
    for r in rows:
        if r["cell"] == "P":
            continue
        path = source(folder, r)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = path.with_suffix(".json")
        if not meta.exists():
            data = download("https://www.openml.org/api/v1/json/data/" + r["did"])
            description(data, r)
            meta.write_bytes(data)
        if not path.exists():
            require(r["source"].startswith("https://data.openml.org/datasets/"), "Unexpected host")
            raw = download(r["source"])
            require(sha(raw) == r["sha256"], path.name)
            path.write_bytes(raw)


def inspect(folder, r):
    full = table(folder, r)
    if r["cell"] != "P":
        description(source(folder, r).with_suffix(".json").read_bytes(), r)
    df = full.dropna(subset=[r["target"]])
    arms, y = [], None
    try:
        y = lib.numeric_target(df[r["target"]])
    except ValueError:
        status = "nonnumeric"
    else:
        if len(np.unique(y)) <= 2:
            status = "binary or constant"
        else:
            arms = design.arms_for(y)
            status = "eligible" if len({design.TASK_OF[a] for a in arms}) >= 2 else "one task"
    require(status == r["eligibility"], "Eligibility changed for " + r["instance_id"])
    return df, y, arms


def folds(i, df):
    splits = lib.make_folds(len(df), 5, 0)
    assignment = np.empty(len(df), dtype=np.int8)
    for j, (_, test) in enumerate(splits):
        assignment[test] = j
    pairs = np.column_stack([df.index, assignment]).astype("<i8")
    ref = next(r for r in read(BENCH / "fold_hashes.csv") if r["instance_id"] == i)
    require(sha(pairs.tobytes()) == ref["row_fold_sha256"] and len(df) == int(ref["n"]),
            "Split mismatch for " + i)
    return splits, assignment


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--fetch", action="store_true", help="Download missing sources")
    ap.add_argument("--archive", type=Path, help="Local MLTaskBench v2 dataset.zip for --fetch")
    ap.add_argument("--out", type=Path, default=WORK)
    args = ap.parse_args()
    rows = manifest()
    if args.fetch:
        fetch(rows, args.data, args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "fold_assignments.csv"
    tmp = out.with_suffix(".part")
    hgb = ag = eligible = 0
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["instance_id", "original_row", "fold"])
        for r in rows:
            df, _, arms = inspect(args.data, r)
            if r["eligibility"] != "eligible":
                continue
            i = r["instance_id"]
            _, labels = folds(i, df)
            writer.writerows((i, row, fold) for row, fold in zip(df.index, labels))
            eligible += 1
            hgb += 5 * len(arms)
            ag += 2 * len({design.TASK_OF[a] for a in arms})
    require((eligible, hgb, ag) == (137, 3110, 970), "Unexpected inventory")
    tmp.replace(out)
    print("Verified all 269 tables, 137 fold assignments and the 3110 + 970 fit plan", out)


if __name__ == "__main__":
    main()
