# Human reference and disagreement checks

[The reader guide](reader_instructions.txt) records the supplied instructions. Two primary readers evaluated each target under C0, C1 and C2. A third rated every stage of targets with a disagreement at any stage. The majority threshold was two for each included task and for a preferred task within that set. NONE indicates no majority preference. Every pooled set was non-empty.

Run `python scripts/build_replication_reference.py` from the repository root to check the public summaries.

- [Disagreement counts](disagreement_summary.csv) split each condition into four mutually exclusive cells. A difference in the set only occurred 96 times, a difference in preference only 41 times and both together 75 times. The total of 212 includes 118 at C0, 45 at C1 and 49 at C2.
- The [pooled reference](../../benchmark/replication/reference_labels.csv) records 128 distinct targets with three ratings in each of three conditions, giving 384 third-reader ratings. The two primary readers each covered all 807 comparisons.
- [Vote histograms](aggregated_votes.csv) show how many targets received zero through three votes per condition, task and field. The sum of the two- and three-vote cells must equal the number of majority decisions that include the task, or name it as favourite for the preference field. The [paired counts](../agreement/replication.csv) permit pre-adjudication agreement checks.

These summaries omit individual ratings. A public check can verify margins and totals. Verifying each decision requires the restricted coded export. Use `python scripts/build_replication_reference.py --ratings /private/ratings.csv` to rebuild all sets and preferences in memory and compare with the released rows. Required columns are `annotator` (A, B, C), `instance_id`, `condition`, `plausible_task_set` (pipe separated) and `most_likely_task`. Optional `--out .replication/audit` writes only aggregate tables.

The original individual submission files and explanations were unavailable. No explanations or individual source submissions were reconstructed. See the [quality log](../../benchmark/replication/quality_checks.csv) for early exposure and data issues.
