"""Reproduce the Introduction's CSV rule counts and preliminary five-fold RMSE comparison."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def score():
    pool = pd.read_csv(ROOT / "benchmark/candidate_pool.csv")
    reg = pool[(pool.source == "OpenML") & pool.skip_reason.isna()
               & (pool.openml_task_type == "Supervised Regression")]
    counts = {rule: int(reg[f"rule_{rule}_csv"].eq("multiclass").sum()) for rule in ("autogluon", "sklearn")}
    selected = reg[reg.rule_autogluon_csv == "multiclass"]
    folds = pd.read_csv(ROOT / "results/preliminary/autogluon_rmse.csv")
    keys = ["candidate_id", "fold"]
    expected = pd.MultiIndex.from_product([selected.candidate_id, range(5)], names=keys)
    if not folds.set_index(keys).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one paired result per selected target and fold")
    meta = selected.set_index("candidate_id").loc[folds.candidate_id].reset_index()
    if not (folds.dataset.eq(meta.dataset_name) & folds.target.eq(meta.target_column)
            & folds.n_unique_target.eq(meta.n_unique_target) & (folds.n_train + folds.n_test).eq(meta.n_samples)
            & folds.rmse_regression.gt(0) & folds.rmse_multiclass.ge(0)).all():
        raise ValueError("Invalid fold metrics or target metadata")

    means = folds.groupby(["candidate_id", "dataset", "target"])[["rmse_regression", "rmse_multiclass"]].mean()
    means["increase_pct"] = 100 * (means.rmse_multiclass / means.rmse_regression - 1)
    return len(reg), counts, means


if __name__ == "__main__":
    n, counts, results = score()
    for name, count in counts.items():
        print(f"{name} classified {count}/{n} registered regression targets as multiclass")
    print(results.round(4).to_string())
    print(f"Increase across targets: {results.increase_pct.min():.2f}% to {results.increase_pct.max():.2f}%")
