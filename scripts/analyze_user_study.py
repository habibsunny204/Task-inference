"""Check public Tables F.1/F.2, or regenerate aggregates from restricted questionnaire responses."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from policy_regret import TASKS, ROOT
from replication_data import require

STUDY = ROOT / "user_study"
CHOICES = [*TASKS, "UNSURE"]
GROUPS = {"ambiguity_type": ["EPISTEMIC", "REPRESENTATIONAL", "NONE"],
          "framing": ["plain", "consequence"], "scenario_intent": TASKS}


def cards():
    items = pd.read_csv(STUDY / "scenario_cards.csv").set_index("question_id")
    require(len(items) == items.index.nunique() == 24 and items.page.tolist() == list(range(1, 25)),
            "The questionnaire must contain exactly 24 ordered cards")
    return items


def exact_percentiles(counts, n_items):
    """Exact participant bootstrap. Integer coefficients count all 11**11 ordered draws."""
    n = len(counts)
    require(n == 11, "Fixed to this study's sample size for int64 arithmetic")
    histogram = np.bincount(counts).astype(np.int64)
    distribution = np.array([1], dtype=np.int64)
    for _ in range(n):
        distribution = np.convolve(distribution, histogram)
    # First value whose empirical CDF reaches 1/40 or 39/40.
    return np.searchsorted(40 * distribution.cumsum(), [n ** n, 39 * n ** n]) / (n * n_items)


def groups(items):
    yield "all", "all", np.ones(len(items), dtype=bool)
    for key, values in GROUPS.items():
        for v in values:
            yield key, v, (items[key] == v).to_numpy()


def summarize(items, answers):
    require(answers.shape == (11, 24) and set(answers) == set(items.index), "Expected 11 x 24 choices")
    answers = answers[items.index].to_numpy()
    require(np.isin(answers, CHOICES).all(), "Unexpected or missing choice")
    correct = answers == items.scenario_intent.to_numpy()
    rows = []
    for key, value, mask in groups(items):
        n = int(mask.sum())
        row = dict(group=key, level=value, items=n, answers=11 * n)
        for name, indicator in [("correct", correct), ("unsure", answers == "UNSURE")]:
            counts = indicator[:, mask].sum(axis=1)
            row[name] = counts.sum()
            row[name + "_low"], row[name + "_high"] = exact_percentiles(counts, n)
        rows.append(row)
    matrix = pd.DataFrame({task: [(answers[:, items.scenario_intent == goal] == task).sum()
                                  for goal in TASKS] for task in CHOICES},
                          index=pd.Index(TASKS, name="scenario_intent"))
    return pd.DataFrame(rows), matrix, correct


def verify(items, rates, matrix):
    require(matrix.index.tolist() == TASKS and matrix.columns.tolist() == CHOICES, "Task order")
    require((matrix >= 0).all().all(), "Negative count")
    require(len(rates) == 1 + sum(map(len, GROUPS.values())), "Incomplete F.1")
    for key, value, mask in groups(items):
        group = rates[(rates.group == key) & (rates.level == value)]
        require(len(group) == 1, value)
        r = group.iloc[0]
        require(r["items"] == mask.sum() and r.answers == 11 * mask.sum(), value)
        require(0 <= r.correct <= r.answers - r.unsure <= r.answers, value)
        for name in ("correct", "unsure"):
            require(0 <= r[name + "_low"] <= r[name] / r.answers <= r[name + "_high"] <= 1, value)
        if key == "scenario_intent":
            require((matrix.loc[value].sum(), matrix.at[value, value], matrix.at[value, "UNSURE"]) ==
                    (r.answers, r.correct, r.unsure), value)
    for key in ("all", *GROUPS):
        subset = rates[rates.group == key]
        require(tuple(subset[["answers", "correct", "unsure"]].sum()) == (264, 117, 13), key)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses", help="Restricted wide CSV, one row per participant, or - for stdin")
    ap.add_argument("--out", type=Path, help="Directory for regenerated aggregate tables")
    ap.add_argument("--model", action="store_true", help="Fit the crossed logistic model with private data")
    args = ap.parse_args()
    items = cards()
    rates = pd.read_csv(STUDY / "aggregate_response_rates.csv")
    matrix = pd.read_csv(STUDY / "confusion_matrix.csv", index_col=0)
    verify(items, rates, matrix)
    if args.responses:
        private = pd.read_csv(sys.stdin if args.responses == "-" else args.responses)
        fresh, counts, correct = summarize(items, private)
        verify(items, fresh, counts)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            fresh.to_csv(args.out / "aggregate_response_rates.csv", index=False)
            counts.to_csv(args.out / "confusion_matrix.csv")
        pd.testing.assert_frame_equal(fresh, rates, check_exact=False, atol=1e-12, rtol=0)
        pd.testing.assert_frame_equal(counts, matrix)
        if args.model:
            from study_model import fit
            print(fit(items, correct).round(5).to_string(index=False))
    elif args.out or args.model:
        ap.error("--out and --model require --responses")
    print(rates.to_string(index=False))
    print(matrix.to_string())
    print("F.1 and F.2 agree. 117/264 correct, 13/264 unsure.")


if __name__ == "__main__":
    main()
