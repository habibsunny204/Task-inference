"""Verify aggregate adjudication, optionally reconstruct the reference from private coded votes."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from replication_data import BENCH, ROOT, read, require

OUT = ROOT / "annotation/replication"
CONDITIONS = ("C0", "C1", "C2")
TASKS = ("BINARY", "MULTICLASS", "ORDINAL", "COUNT_REGRESSION", "CONTINUOUS_REGRESSION")


def reference():
    rows = read(BENCH / "reference_labels.csv")
    grid = {(r["instance_id"], c) for r in read(BENCH / "targets.csv") for c in CONDITIONS}
    ref = {(r["instance_id"], r["condition"]): r for r in rows}
    require(len(rows) == len(ref) == len(grid) == 807 and set(ref) == grid, "coverage")
    return ref


def reconstruct(path, out):
    ref = reference()
    votes = defaultdict(dict)
    for r in read(path):
        key = (r["instance_id"], r["condition"])
        reader = r["annotator"]
        tasks, choice = set(r["plausible_task_set"].split("|")), r["most_likely_task"]
        require(reader in ("A", "B", "C") and reader not in votes[key], "reader or duplicate")
        require(tasks <= set(TASKS) and (choice in tasks or (choice == "NONE" and len(tasks) > 1)), "vote")
        votes[key][reader] = tasks, choice
    require(set(votes) == set(ref) and all({"A", "B"} <= set(v) for v in votes.values()), "coverage")
    disputed = {i for (i, c), v in votes.items() if v["A"] != v["B"]}
    disagreement, aggregate = [], []
    for c in CONDITIONS:
        diffs = Counter()
        hist = defaultdict(Counter)
        for (i, stage), v in votes.items():
            if stage != c:
                continue
            require(("C" in v) == (i in disputed), "third-reader coverage")
            (a, x), (b, y) = v["A"], v["B"]
            diffs[a != b, x != y] += 1
            majority = set()
            preferred = "NONE"
            for t in TASKS:
                ns = sum(t in s for s, _ in v.values())
                npref = sum(t == p for _, p in v.values())
                hist[t, "set"][ns] += 1
                hist[t, "preference"][npref] += 1
                if ns >= 2:
                    majority.add(t)
                    if npref >= 2:
                        preferred = t
            gold = ref[i, c]
            require(majority == set(gold["plausible_task_set"].split("|"))
                    and preferred == gold["most_likely_task"] and len(v) == int(gold["readers"]),
                    "Pooled decision mismatch")
        disagreement.append(dict(condition=c, agree_both=diffs[False, False], set_only=diffs[True, False],
                                 preference_only=diffs[False, True], both=diffs[True, True]))
        for (task, field), counts in hist.items():
            aggregate.append(dict(condition=c, task=task, field=field,
                                  **{f"votes_{j}": counts[j] for j in range(4)}))
    if out:
        out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("disagreement_summary.csv", disagreement), ("aggregated_votes.csv", aggregate)]:
        if out:
            with (out / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            require(read(OUT / name) == [{k: str(v) for k, v in r.items()} for r in rows], name)
    print("Private check passed for all 807 pooled sets, preferences and reader counts.")


def verify(folder=OUT):
    ref = reference()
    triples = [(i, c) for (i, c), r in ref.items() if r["readers"] == "3"]
    require(len(triples) == 384 and len({i for i, _ in triples}) == 128, "third-reader totals")
    pairs = read(ROOT / "annotation/agreement/replication.csv")
    diffs = read(folder / "disagreement_summary.csv")
    require([r["condition"] for r in diffs] == list(CONDITIONS), "disagreement rows")
    totals = Counter()
    for row in diffs:
        c = row["condition"]
        values = {k: int(v) for k, v in row.items() if k != "condition"}
        require(sum(values.values()) == 269 and min(values.values()) >= 0, c)
        for k, field in [("set_only", "plausible_task_set"), ("preference_only", "most_likely_task")]:
            count = sum(int(r["count"]) for r in pairs if r["condition"] == c and r["field"] == field
                        and r["response_1"] != r["response_2"])
            require(count == values[k] + values["both"], field)
        totals.update(values)
    require(totals["set_only"] + totals["preference_only"] + totals["both"] == 212, "joint count")
    hist = read(folder / "aggregated_votes.csv")
    expected = {(c, t, f) for c in CONDITIONS for t in TASKS for f in ("set", "preference")}
    for r in hist:
        c, t, f = r["condition"], r["task"], r["field"]
        expected.remove((c, t, f))
        counts = [int(r[f"votes_{j}"]) for j in range(4)]
        n = sum(t in v["plausible_task_set"].split("|") if f == "set" else t == v["most_likely_task"]
                for (_, stage), v in ref.items() if stage == c)
        require(sum(counts) == 269 and min(counts) >= 0 and sum(counts[2:]) == n, "majority totals")
    require(not expected, "missing histograms")
    print("212 disagreements across 128 targets, 384 third-reader ratings. Aggregate checks passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ratings", type=Path, help="Private coded CSV, outside the checkout")
    ap.add_argument("--out", type=Path, help="Optional output for aggregate files only")
    args = ap.parse_args()
    if args.ratings:
        reconstruct(args.ratings, args.out)
    elif args.out:
        ap.error("--out requires --ratings")
    verify(args.out or OUT)
