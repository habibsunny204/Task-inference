"""Post-hoc probability of a costly choice in Tables 15 and 16.

    python scripts/score_threshold.py --output results/downstream/replication/threshold.csv

The three rankings share TIA-v2 actions. For each possible intent, the new
score counts its probability if estimated relative regret exceeds 0.10.
For a set-valued reference, evaluation applies the threshold to mean regret.
The score therefore serves as a proxy for the observed event.
"""
import argparse
from pathlib import Path

import pandas as pd

import policy_regret as pr
import score_replication as sr

THRESHOLD = 0.10
KEYS = ["instance_id", "condition"]
OUTPUT = sr.RESULTS / "downstream/replication/threshold.csv"


def threshold_scores(runs, predictions):
    """Use only nested HGB decision folds. Missing intended tasks add zero mass."""
    nested = runs[(runs.engine == "hgb") & runs.fold.isin([0, 1, 2])]
    tables = pr.tables_from_runs(nested)
    scores = {}
    for i, table in tables.items():
        regret = pr.regret_matrix(table)
        for condition, row in predictions.loc[i].iterrows():
            action = row.tia_v2
            # NaN for an unavailable intent fails the strict comparison.
            scores[i, condition] = sum(
                row["p_" + t] for t in pr.TASKS if regret.at[action, t] > THRESHOLD
            )
    result = pd.Series(scores, name="p_costly").rename_axis(KEYS)
    assert len(result) == 3 * 137 and result.between(0, 1 + 1.e-12).all()
    return result


def compare(frame, sample, engine, families):
    """Compare fixed rankings within each condition, then bootstrap paired totals."""
    ids = sorted(frame.instance_id.unique())
    k = int(len(ids) * 0.10 + 0.5)
    totals, paired = [], []
    for c in sr.CONDS:
        f = frame[frame.condition == c].set_index("instance_id").loc[ids]
        assert len(f) == len(ids) and f[engine].notna().all()
        # IDs are ascending, so the first ID wins any tie.
        selected = {
            "confidence": f.confidence.nsmallest(k).index,
            "expected_regret": f.expected_regret.nlargest(k).index,
            "p_costly": f.p_costly.nlargest(k).index,
        }
        costly = f[engine].gt(THRESHOLD).astype(int)
        left = pd.DataFrame({"never": costly})
        for rule, questions in selected.items():
            assert len(questions) == k
            left[rule] = costly.mask(costly.index.isin(questions), 0)
        totals.append(dict(condition=c, **left.sum().to_dict(),
                           shared_er_p=len(selected["expected_regret"].intersection(selected["p_costly"]))))
        paired.append(left)
    counts = pd.DataFrame(totals).set_index("condition")
    counts.loc["Total"] = counts.sum()
    differences = sum(paired)
    for first, second in [("confidence", "expected_regret"), ("confidence", "p_costly"),
                          ("p_costly", "expected_regret")]:
        delta = differences[first] - differences[second]
        lo, hi = sr.interval(delta, families)
        name = first + "_minus_" + second
        counts.loc["Total", [name, name + "_lo95", name + "_hi95"]] = [delta.sum(), lo, hi]
    return counts.reset_index().assign(sample=sample, engine=engine, targets=len(ids),
                                       questions_per_condition=k)


def score(root=sr.ROOT):
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    bench = root / "benchmark/replication"
    targets = pd.read_csv(bench / "targets.csv").set_index("instance_id").sort_index()
    pred = pd.read_csv(root / "results/systems/replication/predictions.csv").set_index(KEYS).sort_index()
    runs = pd.read_csv(root / "results/downstream/replication/runs.csv")
    scores = threshold_scores(runs, pred)
    ref = pd.read_csv(bench / "reference_labels.csv").set_index(KEYS).sort_index()
    c2 = ref.xs("C2", level="condition").plausible_task_set
    frame = sr.decisions(runs, targets, c2, pred).join(scores, on=KEYS, validate="one_to_one")
    assert len(frame) == 408 and frame.p_costly.notna().all()
    matched = frame.dropna(subset=["ag"])
    assert len(matched) == 381
    families = targets.family.copy()
    for group in sr.LINKED:
        families.loc[list(group)] = group[0]
    return pd.concat([compare(frame, "scorable", "hgb", families),
                      compare(matched, "matched", "hgb", families),
                      compare(matched, "matched", "ag", families)], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=sr.ROOT,
                        help="Optional input directory for an extracted v1.0.0 archive")
    parser.add_argument("--output", type=Path, help="Save the full comparison as a CSV")
    args = parser.parse_args()
    result = score(args.root.resolve())
    counts = ["sample", "engine", "condition", "targets", "questions_per_condition",
              "never", "confidence", "expected_regret", "p_costly", "shared_er_p"]
    print(result[counts].to_string(index=False))
    contrast = "p_costly_minus_expected_regret"
    columns = ["sample", "engine", contrast, contrast + "_lo95", contrast + "_hi95"]
    print(result.loc[result.condition == "Total", columns].round(2).to_string(index=False))
    if args.output:
        result.to_csv(args.output, index=False, float_format="%.8f", lineterminator="\n")
