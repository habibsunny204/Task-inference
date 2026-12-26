"""Verify the sample, duplicate rule, screening decisions, folds and aggregate votes."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd

from build_replication_reference import reference, verify
from replication_data import BENCH, ROOT, manifest, read, require, sha, table
from score_replication import DUPLICATES, LINKED


def check(data=None):
    rows = manifest()
    targets = {r["instance_id"]: r for r in rows}
    ids = [f"T{k:03d}" for k in range(1, 270)]
    random.Random(202612150).shuffle(ids)
    require(all(ids.pop() == r["instance_id"] for r in rows), "blinded IDs")
    require(Counter(r["cell"] for r in rows) == {"P": 210, "H1": 20, "H2": 14, "H3": 25}, "strata")
    require(Counter(r["source_id"][0] for r in rows) == {"M": 210, "R": 53, "H": 6}, "sources")
    require(Counter(r["source_id"][0] for r in rows if r["prior_audit"] == "1") ==
            {"M": 34, "H": 6}, "audit overlap")
    require(len({r["did"] for r in rows}) == 269, "duplicate source ID")
    for r in rows:
        require(re.fullmatch("[a-f0-9]{64}", r["sha256"]), "invalid source hash")
    primary = read(ROOT / "data/external/mltaskbench/targets.csv")
    require([(r["source_id"], r["did"], r["target"]) for r in rows if r["cell"] == "P"] ==
            [(r["instance_id"], r["did"], r["target_variable"]) for r in primary if r["primary"] == "True"],
            "MLTaskBench membership or order")
    log = read(BENCH / "selection_log.csv")
    require(len(log) == 728 and [(r["instance_id"], r["did"], r["cell"]) for r in log
                                if r["decision"] == "selected"] ==
            [(r["instance_id"], r["did"], r["cell"]) for r in rows if r["cell"] != "P"], "OpenML log")
    eligible = {i for i, r in targets.items() if r["eligibility"] == "eligible"}
    folds = read(BENCH / "fold_hashes.csv")
    plan = json.loads((BENCH / "ag_inputs.json").read_bytes())
    require(eligible == {r["instance_id"] for r in folds} == {r["id"] for r in plan}, "fold coverage")
    require(len(eligible) == len(plan) == len(folds) == 137 and
            sum(int(r["n"]) for r in folds) == 1079812, "fold sizes")
    with gzip.open(BENCH / "fold_assignments.csv.gz", "rt", encoding="utf-8") as stream:
        assignments = pd.read_csv(stream)
    require(len(assignments) == 1079812 and set(assignments.instance_id) == eligible, "assignment grid")
    grouped = assignments.groupby("instance_id")
    for info in folds:
        i = info["instance_id"]
        pairs = grouped.get_group(i)[["original_row", "fold"]].to_numpy(dtype="<i8")
        require(sha(pairs.tobytes()) == info["row_fold_sha256"] and len(pairs) == int(info["n"]),
                "fold hash " + i)
        require(np.all(np.diff(pairs[:, 0]) > 0) and set(pairs[:, 1]) == set(range(5)), "split " + i)
    require([sum(2 * len(r["tasks"]) for r in plan if r["shard"] == s) for s in range(1, 5)]
            == [240, 246, 242, 242], "AutoGluon shards")
    quality = read(BENCH / "quality_checks.csv")
    pairs = [(r["instance_id"], r["related_id"]) for r in quality if r["related_id"]]
    require([i for i, j in pairs] == DUPLICATES and ("T188", "T114") in pairs and
            all(any(i in g and j in g for g in LINKED) for i, j in pairs), "vector pairs")
    require(eligible.isdisjoint({"T182", "T113"}), "exposure flags")
    c2 = [r for (i, c), r in reference().items() if c == "C2" and i not in DUPLICATES]
    require(len(c2) == 264 and sum("|" in r["plausible_task_set"] for r in c2) == 39, "C2 sensitivity")
    verify()
    if data:
        from prepare_replication import folds as split, inspect
        for r in rows:
            df, _, _ = inspect(data, r)
            if r["instance_id"] in eligible:
                split(r["instance_id"], df)
        for i, j in pairs:
            a, b = targets[i], targets[j]
            require(table(data, a)[a["target"]].equals(table(data, b)[b["target"]]), "vectors " + i)
        print("Source bytes, OpenML descriptions, fold assignments and five vector pairs agree.")
    print("269 targets, including 53 newly selected cases and 40 reassessed targets. Sample checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, help="Also verify source bytes and regenerate folds")
    check(ap.parse_args().data)
