# Ambiguity-aware predictive task inference for tabular AutoML with cost-aware clarification

[![Zenodo project DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25684929.svg)](https://doi.org/10.5281/zenodo.25684929)

Code and benchmarks for the manuscript. Given a tabular target column, TIA infers its predictive task (binary,
multiclass, ordinal, count or continuous regression), returns the set of defensible tasks and uses expected
downstream regret to decide when to ask the user.

The [development benchmark](#benchmark) contains 56 targets. The [human replication](#human-replication)
uses 269 targets. Both evaluations use three levels of evidence, from target values alone to full documentation.

Start with the [table-to-script guide](docs/tables.md). The [replication instructions](docs/replication.md)
cover full source verification and new fits. The [reader audit](annotation/replication/) and
[user study](user_study/) distinguish public aggregate checks from analyses requiring restricted data.

## Requirements

Python 3.12 or later. The pinned versions were tested with Python 3.14.

```
pip install -r requirements.txt
python scripts/score_preliminary.py           # Introduction, CSV rule counts and five-fold RMSE
python scripts/score_replication.py           # scores the 269 targets from the supplied CSVs
python scripts/score_threshold.py             # post-hoc probability ranking in Tables 15 and 16
python scripts/verify_replication_integrity.py
python scripts/analyze_user_study.py          # Tables F.1 and F.2
python scripts/simulate_measured_users.py     # Table 17
python -m unittest discover -s tests -v
```

These checks run offline after installation. To reproduce the development benchmark from the
original annotations, follow [Evaluation](#evaluation) in order.

## Benchmark

56 real targets, each with a set of plausible tasks under three information conditions: C0 (values), C1 (plus column
names) and C2 (plus documentation).

| file | content |
|---|---|
| `benchmark/reference_labels.csv` | adjudicated plausible set and most likely task per target and condition (hash in `reference_labels.sha256`) |
| `benchmark/reference_instances.csv` | one row per target: source dataset, target column, C2 set |
| `annotation/packets/` | evidence for each target and condition, rebuilt from the source tables by `scripts/build_annotation_packets.py` and checked against the original LLM prompt hashes |
| `annotation/annotator_1/`, `annotation/annotator_2/` | the two annotators' independent sheets |
| `annotation/adjudication/` | every disagreement with its adjudicated decision and reason |
| `benchmark/group_c/` | 20 transformed targets whose task is known by construction |
| `data/raw/` | the 36 OpenML tables (licences in `data/LICENSES.md`); TOC-UCO is fetched by `scripts/fetch_tocuco.py` |

## Training

TIA is trained without any benchmark label and without an LLM, on labels derived from source metadata and on
controlled transformations.

| step | code | output |
|---|---|---|
| derived training labels | `scripts/build_silver_pool.py` | `benchmark/silver/pool_silver.csv` |
| instance store (Google Colab) | `colab/task_inference_data/` | |
| TIA-v1 and TIA-v2 (Google Colab) | `colab/task_inference_method/` | `results/systems/tia_v1/`, `results/systems/tia_v2/` |

## Baselines and downstream fits

| what | code | output |
|---|---|---|
| AutoML rules and heuristic sets | `scripts/run_rules.py` | `results/systems/rules/` (frozen, with hash) |
| zero-shot LLMs (prompt: `prompt_system.md`) | `colab/task_inference_llm_baseline/`, `colab/task_inference_llm_strong/` | `results/systems/llm/`, `results/systems/llm_strong/` (raw answers) |
| SortingHat | `colab/task_inference_sortinghat/` | `results/systems/sortinghat/` |
| gradient-boosting fit of every task formulation | `scripts/run_downstream_ambiguity.py` | `results/downstream/hgb_fits/` |
| AutoGluon forced into each task | `colab/task_inference_e2e/` | `results/downstream/autogluon_fits/` |
| nested decision fits, proxy refit, robustness of TIA | `colab/task_inference_nested/`, `colab/task_inference_proxy/`, `colab/task_inference_robustness/` | `results/downstream/`, `results/systems/tia_robustness/` |
| nested evaluation on five new fold seeds (Colab or Kaggle) | `colab/task_inference_seeds/` | `results/downstream/hgb_seed_fits/` |

## Evaluation

Run these commands from the repository root in order. The first two steps are required on a fresh
checkout or source ZIP. They fetch the original tables and rebuild the packets used to check evidence
quotes. Compilation stops before writing any results if a packet is missing or empty.
On Windows, set `$env:PYTHONIOENCODING = "utf-8"` in PowerShell first.

```sh
python scripts/fetch_tocuco.py                       # verify all 20 TOC-UCO development tables
python scripts/build_annotation_packets.py           # 56 targets × 3 conditions
python scripts/verify_prompts.py                     # compare all 912 initial message hashes
python scripts/compile_annotations.py annotation/annotator_1
python scripts/compile_annotations.py annotation/annotator_2
python scripts/annotation_agreement.py annotation/annotator_1 annotation/annotator_2
python scripts/build_reference.py                    # rebuilds the reference from the adjudication
python scripts/score_reference.py                    # task choice, sets, calibration
python scripts/score_group_c.py                      # Group C
python scripts/policy_regret.py --eval hgb           # downstream regret and asking, gradient-boosting fits
python scripts/policy_regret.py --eval ag            # the same, AutoGluon fits
python scripts/policy_regret.py --eval ag_argmax
python scripts/sensitivity_analyses.py
python scripts/review_analyses.py
python scripts/seed_replication.py
python scripts/score_mltaskbench.py                  # external check on MLTaskBench (predictions from the Kaggle notebook)
python manuscript/make_tables.py                     # development tables and figure data
```

Each annotator should have 168 valid rows. At C2, the 56 paired targets give 0.804 agreement and
Cohen’s κ of 0.754 for the most likely task. The outputs match the files in `results/`.
A few probabilities can differ in the last digit (about 1e-16) because the order of a sum varies between runs.
TIA-v2, the nested decision fits, the proxy refit, the robustness run, the new fold seeds, the MLTaskBench check,
`sensitivity_analyses.py`, `review_analyses.py`, `seed_replication.py` and `score_mltaskbench.py` are post hoc, as labelled in
the paper. `pilot` in file names, column values and code is the internal name of the
56-target benchmark.

### File verification

The original C1 and C2 sample tables have one blank line between CSV records. Both packet builders now
write this spacing explicitly with LF line endings. The Group C packets are included in the release.
To regenerate those too, run `python scripts/build_group_c.py` after building the development packets.
`python scripts/verify_prompts.py` reconstructs the initial system and user messages for all 76 targets
under three conditions. It compares them with the SHA-256 digests archived by each of the four models.
This check requires no model weights. It covers the messages before model-specific chat templates and retries.

To score the supplied files directly, run `python scripts/score_reference.py` before rebuilding anything.
It checks the SHA-256 digests of both reference CSVs and the rule predictions. Git and the two generators
use LF line endings for these files on all platforms. The offline tests also rebuild the reference in a
temporary directory and compare it byte for byte with the release.

The [official TOC-UCO ZIP](https://www.uco.es/grupos/ayrna/datasets/TOC-UCO.zip) checked on 28 December 2026
matches all 46 recorded data tables, including all 20 development tables. Upstream renamed
`dr10_realState.csv` to `dr10_realEstate.csv` without changing its bytes. The downloader verifies the
original digest and installs the table under the original name used by the training pool.

The other three files, `metadata.csv`, `train_masks.json` and `train_masks.pkl`, have changed.
The [original manifest](data/tocuco_sha256.csv) remains unchanged. The [downloader](scripts/fetch_tocuco.py)
reports the three known replacements separately and accepts only their recorded or explicitly listed new
digests. Missing files and unknown checksums fail verification. Run `python scripts/fetch_tocuco.py --check`
to check an extracted copy offline. Add `--strict` to require all 49 original checksums.

## Results

Top-1 accuracy of the most likely task on the 34 targets with a single reference task:

| system | C0: values | C1: + names | C2: + documentation |
|---|---|---|---|
| AutoGluon rule | 0.74 | 0.74 | 0.74 |
| SortingHat | 0.56 | 0.71 | 0.71 |
| Qwen3-14B (zero-shot) | 0.82 | 0.82 | 0.97 |
| Phi-4 (zero-shot) | 0.79 | 0.82 | 1.00 |
| TIA-v1 | 0.94 | 0.94 | 0.91 |
| TIA-v2 (post hoc) | 0.91 | 0.94 | 0.91 |

With 34 targets the confidence intervals are wide. The differences between TIA and the 14B LLMs are not significant.

Targets left with a costly choice (relative regret above 10%) among the 56 when TIA-v2 asks six questions (11%):

| regret realized with | questions | C0 | C1 | C2 |
|---|---|---|---|---|
| gradient boosting | none | 2 | 3 | 3 |
| gradient boosting | 6, least confident | 1 | 2 | 3 |
| gradient boosting | 6, highest expected regret | 1 | 1 | 2 |
| AutoGluon | none | 4 | 5 | 4 |
| AutoGluon | 6, least confident | 3 | 4 | 4 |
| AutoGluon | 6, highest expected regret | 3 | 3 | 3 |

With larger budgets, asking the least confident targets does better.

The external check (post hoc) measures top-1 accuracy on the 210 MLTaskBench targets whose tables share no records with a
training or benchmark table. The labels are binary, multiclass or regression. An ordinal answer counts for multiclass or regression.
The notebook `colab/task_inference_mltaskbench/mltaskbench_kaggle.ipynb` reads the tables from Zenodo. The target list and the
overlap decisions are in `data/external/mltaskbench/`.

| system | C0: values | C1: + names | C2: + documentation |
|---|---|---|---|
| AutoGluon rule | 0.95 | 0.95 | 0.95 |
| TIA-v1 | 0.91 | 0.94 | 0.91 |
| TIA-v2 (post hoc) | 0.94 | 0.94 | 0.94 |

Every paired difference between TIA-v2 and the AutoGluon rule has a 95% interval that includes zero.

## Human replication

The exploratory replication uses the same 210 MLTaskBench targets with new human judgements and 59 difficult
OpenML targets. Of the 59, 53 were newly selected when reconstructing the sample. The 40 targets from an earlier
audit received fresh ratings and count once. The selected cases limit generalisation to other datasets.

| file | content |
|---|---|
| [targets.csv](benchmark/replication/targets.csv) | source IDs, target columns, sampling groups, families and eligibility |
| [reference_labels.csv](benchmark/replication/reference_labels.csv) | pooled task sets and preferences for 269 targets under C0, C1 and C2 |
| [replication.csv](annotation/agreement/replication.csv) | counts of paired sets and preferences before adjudication, grouped by condition |
| [predictions.csv](results/systems/replication/predictions.csv) | TIA-v1, TIA-v2 and AutoGluon rule choices, with the five TIA-v2 probabilities |
| [runs.csv](results/downstream/replication/runs.csv) | fold metrics for gradient boosting and AutoGluon, including failed attempts |
| [score_replication.py](scripts/score_replication.py) | agreement, ambiguity, paired accuracy tests, clarification policies and sensitivity checks |
| [score_threshold.py](scripts/score_threshold.py) | compares confidence, expected regret and the estimated probability of a costly choice |
| [threshold.csv](results/downstream/replication/threshold.csv) | counts by condition, question overlap and paired intervals for Tables 15 and 16 |

`instance_id` links the target-level files. For group P, `source_id` links to the
[MLTaskBench target list](data/external/mltaskbench/targets.csv). For H1–H3, `did` is the OpenML dataset ID.
H1 covers integer targets with 3–30 levels, H2 covers integer targets with more than 30 levels and H3 covers
nominal integer codes with 3–30 levels.

Two readers assessed every target. A third assessed all three conditions for each of the 128 targets with a
disagreement. A task needed two votes to enter the reference set. A preferred task also needed two votes.
`NONE` records the absence of a majority preference. The agreement file counts pairs of responses for sets
and preferences separately. It has no target identifiers.

| evidence | identical sets (269) | multiple tasks after adjudication (269) | TIA-v1 correct (228) | TIA-v2 correct (228) | AutoGluon rule correct (228) |
|---|---:|---:|---:|---:|---:|
| C0 | 165 | 141 | 175 | 180 | 184 |
| C1 | 233 | 78 | 177 | 183 | 184 |
| C2 | 238 | 41 | 179 | 186 | 184 |

Accuracy uses the 228 targets with a single plausible task at C2 in every comparison. The paired tests give
no evidence of an accuracy difference between TIA-v2 and the AutoGluon rule.

### Costly choices after clarification

Each policy asks about 10% of the targets per condition, rounded to the nearest integer with ties up.
Counts sum over C0–C2. A costly choice has relative regret above 0.10. Each answer is assumed to resolve the choice.
TIA-v2 supplies task probabilities. Gradient boosting on folds 0–2 supplies the [regret estimates](scripts/policy_regret.py).
Folds 3 and 4 measure downstream loss. The post-hoc probability ranking sums the probabilities of tasks for
which the selected action has estimated relative regret above 0.10. For set-valued references, the evaluation
averages realised regret over evaluable tasks before applying the threshold.

| predictor | targets | questions per condition | never ask | confidence | expected regret | probability (post hoc) | confidence minus expected regret (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| gradient boosting | 136 | 14 | 58 | 50 | 32 | 32 | 18 (6.18 to 31.63) |
| gradient boosting, matched | 127 | 13 | 58 | 48 | 33 | 34 | 15 (3.40 to 27.98) |
| AutoGluon, matched | 127 | 13 | 58 | 51 | 45 | 42 | 6 (−2.35 to 13.89) |

On 136 targets the probability and expected-regret rankings shared 34 of 42 questions. Both left 32 costly
choices. The paired 95% interval for the difference ran from −5.55 to 5.71 choices. The
[table guide](docs/tables.md#probability-of-a-costly-choice) explains how to regenerate the results.

Of 137 eligible targets, one had no evaluable reference task. Two had partial coverage.
AutoGluon Tabular 1.6.3 used the medium-quality preset, two CPUs and a 60-second budget per fit.
The first run recorded 26 failures in 970 attempts. Both matched rows exclude all nine affected targets.
Intervals use 10,000 paired resamples of source families with rankings fixed. The AutoGluon interval includes zero.

In a separate user study, 11 participants identified the intended task in 44% of 264 answers.
The study measured responses to questions. Participants did not run the clarification policies.
Individual survey responses and reader submissions are excluded.

The [measured-user simulation](results/user_study/measured_user_simulation.csv) uses the three
[observed rates](user_study/aggregate_response_rates.csv) on the 56 development targets with six
questions per condition. With gradient boosting the expected costly counts are 8.0 without questions,
10.1 with confidence and 7.3 with expected regret. With AutoGluon they are 13.0, 13.1 and 11.5.
The [blank questionnaire](user_study/questionnaire.pdf) presents the 24 scored questions in the order
all participants saw them. The [study notes](user_study/README.md) explain how framing was assigned.

## Citation

Version 1.0.4 reproduces the original prompt spacing on Windows and Linux and adds the
[preliminary AutoGluon fold results](results/preliminary/autogluon_rmse.csv). The
[table guide](docs/tables.md#preliminary-comparison) explains how to verify them.
The reference labels, model outputs and main results are unchanged from
[v1.0.3](https://doi.org/10.5281/zenodo.25699040).

Version 1.0.3 fixes checksum verification across platforms, accounts for changes in the TOC-UCO download
and checks for missing annotation packets. The data, predictions and results are unchanged from
[v1.0.2](https://doi.org/10.5281/zenodo.25698088).

Version 1.0.2 clarifies the [questionnaire and study design](user_study/README.md). All participants
answered the same 24 questions in a fixed order. The questions, data, analyses and results are unchanged
from [v1.0.1](https://doi.org/10.5281/zenodo.25687072), which introduced the post-hoc probability ranking
for Tables 15 and 16.

Sunny, H. M., Al Kafi, M. A., Hoque, T., & Himel, M. B. U. (2026).
*Ambiguity-aware predictive task inference for tabular AutoML with cost-aware clarification*
(Version 1.0.4) [Computer software]. [GitHub](https://github.com/habibsunny204/Task-inference/tree/v1.0.4)

[CITATION.cff](CITATION.cff) provides the citation in machine-readable form.
The [v1.0.3 tag](https://github.com/habibsunny204/Task-inference/tree/v1.0.3) matches the earlier [Zenodo archive](https://doi.org/10.5281/zenodo.25699040).
The [project DOI](https://doi.org/10.5281/zenodo.25684929) covers all archived versions.
The [v1.0.0 DOI](https://doi.org/10.5281/zenodo.25684930) identifies the original archive.
Cite the original datasets separately.

## License

MIT (`LICENSE`) for the code, annotations, labels and results. The source datasets keep their original licences.
The MLTaskBench metadata in `data/external/mltaskbench/` are CC BY 4.0 (Tsialis et al., [doi:10.5281/zenodo.21649607](https://doi.org/10.5281/zenodo.21649607)).
