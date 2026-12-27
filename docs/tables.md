# Manuscript tables and code

Run commands from the repository root in the [main environment](../README.md#requirements). The offline checks use the stored results.

```sh
python scripts/score_replication.py
python scripts/score_threshold.py
python scripts/verify_replication_integrity.py
python scripts/analyze_user_study.py
python scripts/simulate_measured_users.py
python -m unittest discover -s tests -v
```

| Table | Inputs and computation |
|---|---|
| 1–2 | Literature comparison and notation, authored in the manuscript. |
| 3–4 | Development composition and ambiguity from `benchmark/reference_instances.csv` and `manuscript/make_tables.py`. |
| 5–8 | `scripts/score_reference.py` and `scripts/sensitivity_analyses.py` supply task choices, paired tests, calibration, ranking and set metrics. |
| 9–10 | `scripts/policy_regret.py` and `scripts/sensitivity_analyses.py` score the development folds under the two predictors. |
| 11–12 | TIA ablations and robustness runs in `results/systems/`, `scripts/review_analyses.py` and `scripts/seed_replication.py`. |
| 13 | `scripts/score_replication.py` reads the paired counts and pooled labels. `scripts/build_replication_reference.py` checks the disagreement and vote summaries. Individual majority reconstruction requires private votes. |
| 14 | `scripts/score_replication.py` uses 228 singleton C2 references, forced predictions and the AutoGluon rule. It also checks the one-per-vector subset. |
| 15 | `scripts/score_threshold.py`, `scorable` rows. 136 targets, 14 questions per condition. Never ask / confidence / expected regret / probability gives 58 / 50 / 32 / 32. |
| 16 | Same script, `matched` rows. 127 targets, 13 questions per condition. In the same order, HGB gives 58 / 48 / 33 / 34 and AutoGluon gives 58 / 51 / 45 / 42. The table's difference compares confidence with expected regret. |
| 17 | `scripts/simulate_measured_users.py` uses the [study aggregates](../user_study/) and development fold results. The [output](../results/user_study/measured_user_simulation.csv) contains oracle and expected counts. |
| A.1 | Silver-label rules in `scripts/build_silver_pool.py`. |
| E.1 | `scripts/score_replication.py` reports full coverage, excluding T188, excluding Venus and keeping one target per vector. Each comparison starts from the scorable HGB sample. |
| F.1–F.2 | `scripts/analyze_user_study.py` verifies aggregate rates and confusion counts. Re-estimating intervals and the Section 9 mixed model requires restricted individual choices. |
| G.1–G.5 | Development asking curves, regret thresholds, robustness, fold design and plug-in policies from `policy_regret.py` and `sensitivity_analyses.py`. |
| G.6–G.9 | Uncertainty, method versions, target contributions and fold rotations from `review_analyses.py`. |
| G.10 | Five additional fold seeds from `seed_replication.py`. |
| G.11–G.14 | Hypothetical answer errors, intervals, paired Brier scores and ask decisions from `review_analyses.py` and `score_reference.py`. G.11 uses fixed error rates. |
| G.15–G.17 | Out-of-fold recall from TIA robustness, coarse-label evaluation from `score_mltaskbench.py` and formulations from `review_analyses.py`. |

The [development commands](../README.md#evaluation) run before `python manuscript/make_tables.py` for the development tables and Appendix G. See [replication](replication.md) for new training runs, [adjudication](../annotation/replication/) for vote checks and [the study](../user_study/) for the separate simulation. A fixed downstream score cannot quantify how a fresh time-limited fit will vary.

## Probability of a costly choice

Regenerate the [aggregate comparison](../results/downstream/replication/threshold.csv) from the stored predictions and fold metrics.

```sh
python scripts/score_threshold.py --output results/downstream/replication/threshold.csv
```

The post-hoc score `p_costly` sums TIA-v2 probabilities for intended tasks whose estimated regret for the chosen action exceeds 0.10. Only nested gradient-boosting folds 0–2 enter this score. An unavailable intended task adds zero mass. We keep the original probabilities. The scorer reuses the [replication decisions and bootstrap](../scripts/score_replication.py) and breaks ranking ties by ascending target ID. Both matched predictors use the same questions.

For evaluation, average regret on folds 3–4 over the evaluable C2 reference tasks, then apply the strict 0.10 threshold. The probability score applies the threshold to each task separately, so it serves as a proxy when the reference contains multiple tasks.

The columns from `never` through `p_costly` count costly choices left. The `shared_er_p` column counts questions selected by both expected regret and probability. Only the `Total` rows report paired differences and 95% intervals. Each difference subtracts the second named count from the first. The intervals use 10,000 source-family resamples with the three conditions together and the rankings fixed.
