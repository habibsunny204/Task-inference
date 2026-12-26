"""Reproduce the exploratory 269-target comparison from the released CSVs.

    python scripts/score_replication.py

The documentation-stage set supplies the reference in all three conditions.
Decision scores use gradient boosting on folds 0-2. Both predictors are evaluated on folds 3-4.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import policy_regret as pr
from score_mltaskbench import mcnemar_p

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark" / "replication"
RESULTS = ROOT / "results"
CONDS = ["C0", "C1", "C2"]
PROBS = ["p_" + t for t in pr.TASKS]
# Keep related tables in the same bootstrap unit even when their source names differ.
LINKED = [("T048", "T034"), ("T177", "T252"), ("T188", "T114"),
          ("T148", "T189", "T078", "T162"), ("T187", "T118")]
DUPLICATES = ["T034", "T252", "T189", "T162", "T188"]


def agreement(pairs, ref, targets):
    """Each cross-tabulation counts the two primary readers' responses before adjudication."""
    rows = []
    for c in CONDS:
        counts = pairs[pairs.condition == c]
        sets = counts[counts.field == "plausible_task_set"]
        choices = counts[counts.field == "most_likely_task"]
        n = len(targets)
        assert sets["count"].sum() == choices["count"].sum() == n
        exact = sets.loc[sets.response_1 == sets.response_2, "count"].sum()
        overlap = 0
        for r in sets.itertuples():
            a, b = set(r.response_1.split("|")), set(r.response_2.split("|"))
            overlap += r.count * len(a & b) / len(a | b)
        same = choices.loc[choices.response_1 == choices.response_2, "count"].sum()
        left = choices.groupby("response_1")["count"].sum()
        right = choices.groupby("response_2")["count"].sum()
        chance = (left * right).sum() / n**2
        multiple = ref.xs(c, level="condition").plausible_task_set.str.contains("|", regex=False)
        primary = targets.cell == "P"
        rows.append(dict(condition=c, identical=exact, jaccard=overlap/n, same_choice=same,
                         kappa=(same/n-chance)/(1-chance), multiple_P=multiple[primary].sum(),
                         multiple_H=multiple[~primary].sum(), multiple=multiple.sum()))
    return pd.DataFrame(rows)


def accuracy(pred, c2):
    single = c2[~c2.str.contains("|", regex=False)]
    rows = []
    for c in CONDS:
        choices = pred.xs(c, level="condition").loc[single.index, ["tia_v1", "tia_v2", "autogluon_rule"]]
        correct = choices.eq(single, axis="index")
        a, b = correct.tia_v2, correct.autogluon_rule
        x, y = int((a & ~b).sum()), int((b & ~a).sum())
        rows.append(dict(condition=c, n=len(single), **correct.sum().to_dict(), v2_only=x, rule_only=y,
                         exact_p=mcnemar_p(x, y)))
    scores = pd.DataFrame(rows)
    order = scores.exact_p.sort_values().index
    scores["holm_p"] = (scores.exact_p.loc[order] * [3, 2, 1]).cummax().clip(upper=1)
    return scores


def decisions(fits, targets, c2, pred):
    hgb = fits[fits.engine == "hgb"]
    ag = fits[fits.engine == "ag"]
    eligible = set(targets.index[targets.eligibility == "eligible"])
    assert len(fits) == 4080 and len(hgb) == 3110 and len(ag) == 970 and hgb.status.eq("ok").all()
    assert set(hgb.instance_id) == set(ag.instance_id) == eligible
    assert not fits.duplicated(["engine", "instance_id", "arm", "fold"]).any()
    for runs, folds in [(hgb, set(range(5))), (ag, {3, 4})]:
        assert all(set(g) == folds for _, g in runs.groupby(["instance_id", "arm"]).fold)
    assert set(zip(hgb.instance_id, hgb.task)) == set(zip(ag.instance_id, ag.task))
    assert fits.loc[fits.status == "ok", ["rmse", "mae", "exact_acc"]].notna().all().all()
    errors = ag[ag.status != "ok"]
    print(f"AutoGluon: {len(ag)} fits, {len(errors)} failures on {errors.instance_id.nunique()} targets")
    print(errors.status.value_counts().to_string())

    nested = hgb[hgb.fold < 3]
    means = nested.groupby(["instance_id", "task", "arm"])[list(pr.HIGHER)].mean()

    def choose(i, task, metric, arms):
        # Pick the continuous formulation on the decision folds alone.
        loss = means.loc[(i, task), metric].reindex(arms)
        if pr.HIGHER[metric]:
            loss = 1 - loss
        best = loss.index[loss == loss.min()].tolist()
        fixed = pr.FIXED_ARM[metric]
        return fixed if not best or fixed in best else sorted(best)[0]

    decision = pr.tables_from_runs(nested)
    held = pr.tables_from_runs(hgb[hgb.fold >= 3], choose)
    matched = pr.tables_from_runs(ag[~ag.instance_id.isin(errors.instance_id)])
    rows = []
    for i in sorted(eligible):
        intended = c2.at[i].split("|")
        d = pr.regret_matrix(decision[i])
        h = pr.regret_matrix(held[i])
        g = pr.regret_matrix(matched[i]) if i in matched else None
        for c in CONDS:
            row = pred.loc[(i, c)]
            action = row.tia_v2
            p = row[PROBS].to_numpy(float)
            assert np.isclose(p.sum(), 1) and pr.TASKS[p.argmax()] == action
            er = sum(prob * d.at[action, t] for prob, t in zip(p, pr.TASKS) if d[t].notna().any())
            rows.append(dict(instance_id=i, condition=c, confidence=p.max(), expected_regret=er,
                             hgb=pr.intended_regret(h, intended, action),
                             ag=pr.intended_regret(g, intended, action) if g is not None else np.nan,
                             full_hgb=all(h[t].notna().any() for t in intended),
                             full_ag=g is not None and all(g[t].notna().any() for t in intended)))
    return pd.DataFrame(rows).dropna(subset=["hgb"])


def interval(delta, families):
    """Resample source families with the three conditions together, holding rankings fixed."""
    group = families.loc[delta.index]
    sums = delta.groupby(group, sort=False).sum().to_numpy()
    sizes = delta.groupby(group, sort=False).size().to_numpy()
    rng = np.random.default_rng(20261215)
    draws = rng.integers(len(sums), size=(10000, len(sums)))
    boot = sums[draws].sum(axis=1) * len(delta) / sizes[draws].sum(axis=1)
    return np.quantile(boot, [0.025, 0.975])


def asking(frame, families, sample, engine):
    ids = sorted(frame.instance_id.unique())
    k = max(1, int(len(ids) * 0.10 + 0.5))
    totals = np.zeros(3, dtype=int)
    delta = pd.Series(0, index=ids)
    for c in CONDS:
        data = frame[frame.condition == c].set_index("instance_id").loc[ids]
        costly = (data[engine] > 0.10).astype(int)
        # The rows are ordered by ID, so tied scores favour the first ID.
        conf = costly.copy()
        conf.loc[data.confidence.nsmallest(k).index] = 0
        regret = costly.copy()
        regret.loc[data.expected_regret.nlargest(k).index] = 0
        delta += conf - regret
        totals += [costly.sum(), conf.sum(), regret.sum()]
        if sample == "scorable":
            print(f"{c}: {costly.sum()} never ask, {conf.sum()} confidence, {regret.sum()} expected regret")
    lo, hi = interval(delta, families)
    return dict(sample=sample, engine=engine, n=len(ids), questions=k, never=totals[0], confidence=totals[1],
                expected_regret=totals[2], difference=delta.sum(), low95=lo, high95=hi)


def score(predictions=None, hgb=None, ag=None):
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    targets = pd.read_csv(BENCH / "targets.csv").set_index("instance_id").sort_index()
    keys = ["instance_id", "condition"]
    ref = pd.read_csv(BENCH / "reference_labels.csv").set_index(keys).sort_index()
    pred = pd.read_csv(predictions or RESULTS / "systems/replication/predictions.csv").set_index(keys).sort_index()
    pairs = pd.read_csv(ROOT / "annotation/agreement/replication.csv")
    fits = pd.read_csv(RESULTS / "downstream/replication/runs.csv")
    for engine, path in (("hgb", hgb), ("ag", ag)):
        if path:
            new = pd.read_csv(path)
            assert new.engine.eq(engine).all() and new.status.notna().all()
            fits = pd.concat([fits[fits.engine != engine], new], ignore_index=True)
            print(f"Using regenerated {engine} results from {path}")
    grid = pd.MultiIndex.from_product([targets.index, CONDS], names=keys)
    assert targets.index.is_unique and len(targets) == 269
    assert ref.index.equals(grid) and pred.index.equals(grid)
    c2 = ref.xs("C2", level="condition").plausible_task_set
    print("Reader agreement and targets with multiple tasks")
    agree = agreement(pairs, ref, targets)
    print(agree.round(3).to_string(index=False))
    print("\nCorrect choices against singleton C2 references")
    correct = accuracy(pred, c2)
    print(correct.round(3).to_string(index=False))
    unique = c2.drop(DUPLICATES)
    print("One per vector, retaining T114:", len(unique), "targets,",
          unique.str.contains("|", regex=False).sum(), "ambiguous")
    print(accuracy(pred, unique).round(3).to_string(index=False))

    print("\nCostly choices across C0-C2")
    families = targets.family.copy()
    for group in LINKED:
        families.loc[list(group)] = group[0]
    frame = decisions(fits, targets, c2, pred)
    matched = frame.dropna(subset=["ag"])
    if matched.empty:
        raise ValueError("No complete AutoGluon targets. Review the fit logs.")
    rows = []
    for sample, data, engines in [("scorable", frame, ["hgb"]), ("matched", matched, ["hgb", "ag"])]:
        full = data.full_hgb if sample == "scorable" else data.full_hgb & data.full_ag
        selections = {"all": data, "full": data[full], "without_T188": data[data.instance_id != "T188"],
                      "without_venus": data[data.instance_id.map(targets.family) != "venus"],
                      "one_per_vector": data[~data.instance_id.isin(DUPLICATES)]}
        for subset, sub in selections.items():
            label = sample if subset == "all" else sample + "/" + subset
            for engine in engines:
                rows.append(asking(sub, families, label, engine))
    summary = pd.DataFrame(rows)
    print(summary.round(2).to_string(index=False))
    return agree, correct, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "hgb", "ag"):
        parser.add_argument("--" + name, type=Path, help="Override the released " + name + " CSV")
    score(**vars(parser.parse_args()))
