# Reproducing the 269-target replication

For a quick check, run the [offline table commands](tables.md). New fits are optional. Run commands from the repository root. Use separate environments because the recorded scikit-learn versions differ. Keep source tables and fit checkpoints in the ignored `.replication/` directory. The release excludes raw replication tables and private ratings.

## 1. Reconstruct the sample

Use Python 3.14.0 and the main HGB requirements.

```sh
python -m pip install -r requirements_replication.txt
python scripts/verify_replication_integrity.py
python scripts/prepare_replication.py --fetch
python scripts/verify_replication_integrity.py --data .replication/sources
```

The fetch command requests the selected members of [MLTaskBench v2](https://doi.org/10.5281/zenodo.21649607) using HTTP ranges. If the server or proxy does not support ranges, supply `--fetch --archive /path/to/dataset.zip`. For OpenML it requests metadata by dataset ID and the recorded Parquet URLs. Respect the licences and access conditions for each source. A changed table, target column or OpenML description fails validation. Obtain the recorded version before continuing.

For existing local copies omit `--fetch` and pass `--data /path/to/sources` with `ml/Mxxx.csv` and `openml/<did>.pq` plus `openml/<did>.json`. The same option applies to prediction, HGB and AutoGluon preparation. OpenML files pass through the original CSV conversion. Drop missing targets before fitting.

- [Targets](../benchmark/replication/targets.csv) and [source hashes](../benchmark/replication/source_hashes.csv) identify the fixed sample. The latter follows sampling order. The identifier shuffle uses Python's Random(202612150) and pops identifiers from the end. The first 210 records match the primary subset of the [MLTaskBench list](../data/external/mltaskbench/targets.csv).
- [OpenML screening](../benchmark/replication/selection_log.csv) records 728 screened IDs. The inventory filter used 100–50,000 rows, at most 500 features, name and source-family exclusions, and available class counts, with selected IDs checked explicitly. The screen required an accessible Parquet file, one target and at least 200 characters of documentation. The additional incomplete search for missing class counts supplied no members.
- H1 covers nonnegative integer targets with 3–30 values. H2 covers integer targets with over 30 values and at least 5% zeros or a maximum of 1,000 or less. H3 covers nominal integer codes with 3–30 values. The screen excluded seed variants and likely aliases and retained the first 13 Venus experiments by ID. The resulting 59 include six previously audited cases and 53 newly selected cases. The earlier membership is unverified. The replication is exploratory. The 40 reassessed targets occur once.
- [Quality checks](../benchmark/replication/quality_checks.csv) lists five matching vector pairs, two exposures and three coverage cases. The paper retains the correctly documented wheat case T114 and drops T188 in the one-per-vector analysis. That leaves 264 targets with 39 ambiguous and 225 singleton C2 references. The HGB subset falls from 136 to 133. Both early exposures involve ineligible downstream targets.
- The [compressed fold assignments](../benchmark/replication/fold_assignments.csv.gz) list 1,079,812 retained observations across 137 eligible targets. Preparation regenerates `.replication/fold_assignments.csv`. `original_row` is the zero-based row before dropping missing targets. The [fold checksums](../benchmark/replication/fold_hashes.csv) hash sequential (original row, fold) pairs as two little-endian signed 64-bit integers per row. Five shuffled folds use seed zero.

## 2. Refit TIA

In a separate Python 3.12.15 environment with scikit-learn 1.6.1 run

```sh
python -m pip install -r requirements_replication_tia.txt
python scripts/predict_replication.py
```

The script reuses the archived MLTaskBench features for 210 targets, computes the 59 OpenML feature rows, refits and calibrates TIA on frozen development training features, and computes the AutoGluon task rule from target values. The feature builder for MLTaskBench is in [the original bundle](../colab/task_inference_mltaskbench/). It checks the frozen 76-instance test predictions, all 807 decisions for each method and the five TIA-v2 probabilities per row with absolute tolerance 1e-9. Output goes to `.replication/predictions.csv`. No human replication labels enter model fitting.

## 3. Fit gradient boosting and prepare AutoGluon inputs

Return to the Python 3.14 HGB environment.

```sh
python scripts/run_replication_hgb.py --only T005 T014 --workers 2
python scripts/run_replication_hgb.py --workers 3
python scripts/run_replication_autogluon.py prepare
```

The first command is a small check. The second resumes per-target files and combines 3,110 fits into `.replication/hgb/runs.csv`. Decision fits train on the other two folds within 0–2. Evaluation fits on folds 3 and 4 each use the other four folds for training. The continuous formulation is selected on decision folds. Specify a fresh `--out` directory for independent reruns.

The third command regenerates the 137 Parquet inputs and checks each byte digest against [the first-run manifest](../benchmark/replication/ag_inputs.json). These files contain source data. Keep them private. Transfer the input directory only to authorised compute storage.

## 4. Run AutoGluon on Linux

Use a separate CPython 3.12.15 Linux environment. The requirements record the cluster environment including CPU PyTorch.

```sh
python -m pip install -r requirements_replication_ag.txt
python scripts/run_replication_autogluon.py check
python scripts/run_replication_autogluon.py fit
```

The default fit command runs the 970 attempts sequentially and resumes from local JSON records, including errors. For parallel jobs, run `fit --shard N` once for each N from 1 through 4, then `collect` against the shared output directory. The original run used up to five concurrent targets. The medium-quality preset used two CPUs, no GPU and 60 seconds per fit. Ordinal predictions use the median. Count models use Poisson objectives. The task-type rule used for Table 14 is separate.

Time limits, hardware and contention can change model selection and failures. The released first run recorded 944 successes and 26 failures on nine targets. Leave that record intact. New runs report exception types. Always use a separate `--out` for retries. A target with any failed fit leaves both matched samples.

## 5. Compare new results

From the main scoring environment run

```sh
python scripts/score_replication.py --predictions .replication/predictions.csv --hgb .replication/hgb/runs.csv --ag .replication/ag/runs.csv
```

Each omitted argument uses the corresponding released output. Label mixed runs explicitly. The scorer ranks by expected regret or confidence, breaks ties by increasing identifier, rounds a 10% budget half up, and evaluates costly choices above 0.10. T072 has no evaluable reference. T125 and T229 have partial coverage and are excluded in the full-coverage sensitivity analysis. Bootstrap intervals resample source families 10,000 times with seed 20261215, retaining all conditions and fixed rankings.
