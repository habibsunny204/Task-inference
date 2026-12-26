"""Shared input checks for the exploratory replication. Never reads human labels."""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark/replication"
WORK = ROOT / ".replication"
DATA = WORK / "sources"


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest():
    targets = {r["instance_id"]: r for r in read(BENCH / "targets.csv")}
    rows = [targets[r["instance_id"]] | r for r in read(BENCH / "source_hashes.csv")]
    require(len(targets) == len(rows) == len({r["did"] for r in rows}) == 269, "target coverage")
    return rows


def source(folder, r):
    return (folder / "ml" / (r["source_id"] + ".csv") if r["cell"] == "P"
            else folder / "openml" / (r["did"] + ".pq"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def description(data, r):
    item = json.loads(data)["data_set_description"]
    require(str(item["id"]) == r["did"] and str(item["version"]) == r["version"]
            and item["default_target_attribute"] == r["target"]
            and sha(item["description"].encode()) == r["description_sha256"],
            f"OpenML description or version changed for {r['instance_id']}")
    return item["description"]


def table(folder, r):
    import pandas as pd

    path = source(folder, r)
    require(sha(path.read_bytes()) == r["sha256"], f"Source checksum mismatch for {path.name}")
    # Preserve the study's Parquet -> CSV -> read_csv conversion, including NA handling.
    data = path if r["cell"] == "P" else io.StringIO(pd.read_parquet(path).to_csv(index=False))
    df = pd.read_csv(data, low_memory=False)
    y = df[r["target"]]
    require((len(df), y.nunique(), y.isna().sum()) ==
            tuple(int(r[k]) for k in ("rows", "distinct", "missing")), r["instance_id"])
    return df
