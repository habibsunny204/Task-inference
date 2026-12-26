"""Refit TIA on frozen inputs and reconstruct the released 807 rows."""
import argparse
import os
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from replication_data import ROOT, DATA, WORK, description, manifest, require, source, table

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "3"
sys.path.extend(str(ROOT / "colab" / ("task_inference_" + d))
                for d in ("method", "data", "robustness", "mltaskbench"))

import numpy as np
import pandas as pd
import build_mltaskbench_bundle as bundle
import mltaskbench_lib as mb


def generate(folder, work, cfg):
    for sub in ("inputs", "tables", "results", "store/targets", "store/meta", "store/samples"):
        (work / sub).mkdir(parents=True)
    for key in ("inputs/features.csv", "inputs/manifest.csv"):
        shutil.copyfile(bundle.FILES[key], work / key)
    (work / "inputs/frozen_check.csv").write_bytes(bundle.frozen_check())
    writer = SimpleNamespace(cfg=cfg["store"], store=work / "store")
    hard, primary, rules = [], {}, {}
    for r in manifest():
        i = r["instance_id"]
        df = table(folder, r)
        t = r["target"]
        rules[i] = mb.rl.AG_MAP.get(mb.rl.rule_autogluon(df[t]), "ERROR")
        if r["cell"] == "P":
            primary[r["source_id"]] = i
        else:
            doc = description(source(folder, r).with_suffix(".json").read_bytes(), r)
            mb.data_lib.Bundle.write(writer, i, df, t, r["dataset"], doc, {})
            hard.append(i)
    require((len(primary), len(hard)) == (210, 59), "sample")
    pd.DataFrame({"instance_id": hard}).to_csv(work / "store/manifest.csv", index=False)
    cols = pd.read_csv(work / "inputs/features.csv", index_col=0, nrows=0).columns
    fh, info = mb.build_features(work, cols)
    require(not info["extra_columns"], "feature schema changed")
    old = ROOT / "results/systems/mltaskbench/features_mltaskbench.csv"
    fp = pd.read_csv(old, index_col=0).loc[list(primary), cols].rename(index=primary)
    pred, fid, _, passed = mb.run_tia(work, cfg, pd.concat([fp, fh]))
    print(fid.to_string(index=False))
    require(passed, "Frozen test predictions changed")
    keys = ["instance_id", "condition"]
    result = pred.pivot(index=keys, columns="system", values="most_likely_task")
    result["autogluon_rule"] = result.index.get_level_values(0).map(rules)
    probs = ["p_" + t for t in mb.TASKS]
    result = result.join(pred[pred.system == "tia_v2"].set_index(keys)[probs]).sort_index()
    # Only now consult the released outputs, for verification.
    frozen = pd.read_csv(ROOT / "results/systems/replication/predictions.csv").set_index(keys).sort_index()
    require(result.index.equals(frozen.index) and len(result) == 807, "prediction grid")
    require(result.iloc[:, :3].equals(frozen.iloc[:, :3]), "changed task decisions")
    np.testing.assert_allclose(result[probs], frozen[probs], atol=cfg["fidelity_tol"], rtol=0)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=WORK / "predictions.csv")
    args = ap.parse_args()
    cfg = json.loads((bundle.B / "config.json").read_bytes())
    mb.check_sklearn(cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        results = generate(args.data, Path(tmp), cfg)
    results.to_csv(args.out)
    print("Verified 807 decisions per method and TIA-v2 probabilities", args.out)


if __name__ == "__main__":
    main()
