"""Table 17. Closed-form expectations from observed accuracy for each ambiguity type."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import policy_regret as pr
from analyze_user_study import STUDY
from replication_data import ROOT, require

OUTPUT = ROOT / "results/user_study/measured_user_simulation.csv"


def matrices(tables):
    return {i: pr.regret_matrix(loss) for i, loss in tables.items()}


def outcome(row, reference, decision, evaluation, rates):
    i = row.instance_id
    p = np.array([getattr(row, "p_" + t) for t in pr.TASKS])
    action = pr.TASKS[p.argmax()]
    score = cost = asked = 0.
    if i in decision and i in evaluation:
        d, r = decision[i], evaluation[i]
        score = sum(prob * d.at[action, t] for t, prob in zip(pr.TASKS, p) if d[t].notna().any())
        intended = [t for t in reference.at[i, "set_C2"].split("|") if r[t].notna().any()]
        cost = int(pr.intended_regret(r, intended, action) > .10)
        # Same uniform alternatives as review_analyses.noisy_users. Unsure counts as wrong.
        fitted = [b for b in pr.TASKS if r[b].notna().any() and r.loc[b].notna().any()]
        mistakes = [r.at[b, t] > .10 for t in intended for b in fitted if b != t]
        if mistakes:
            asked = (1 - rates[reference.at[i, "ambiguity_type"]]) * np.mean(mistakes)
    return dict(confidence=p.max(), expected_regret=score, cost=cost, asked=asked)


def simulate():
    counts = pd.read_csv(STUDY / "aggregate_response_rates.csv")
    counts = counts[counts.group == "ambiguity_type"].set_index("level")
    rates = (counts.correct / counts.answers).to_dict()
    ref = pd.read_csv(ROOT / "benchmark/reference_instances.csv").set_index("instance_id")
    pred = pd.read_csv(ROOT / "results/systems/tia_v2/predictions.csv")
    pred = pred[(pred.system == "v2:forced") & pred.instance_id.isin(ref.index)]
    require(len(ref) == 56 and set(pred.condition) == {"C0", "C1", "C2"}, "Development grid")
    d = matrices(pr.decision_tables("nested"))
    rows = []
    for engine in ("hgb", "ag"):
        r = matrices(pr.eval_tables(engine))
        for c, group in pred.groupby("condition"):
            require(len(group) == group.instance_id.nunique() == 56, c)
            frame = pd.DataFrame(outcome(x, ref, d, r, rates) for x in group.itertuples())
            for name in ("never", "confidence", "expected_regret"):
                selected = frame.iloc[:0] if name == "never" else frame.sort_values(
                    name, ascending=name == "confidence", kind="stable").head(6)
                oracle = int(frame.cost.sum() - selected.cost.sum())
                rows.append(dict(engine=engine, policy=name, questions=len(selected),
                                 oracle=oracle, simulated=oracle + selected.asked.sum()))
    return pd.DataFrame(rows).groupby(["engine", "policy", "questions"], sort=False,
                                      as_index=False)[["oracle", "simulated"]].sum()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write aggregate CSV. Otherwise compare to release.")
    args = ap.parse_args()
    result = simulate()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out, index=False)
    else:
        pd.testing.assert_frame_equal(result, pd.read_csv(OUTPUT), atol=1e-10, rtol=0)
    print(result.round(1).to_string(index=False))
