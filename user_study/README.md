# User study and measured-user simulation

Eleven participants each answered the same 24 Form B questions in the same order. The practice question is excluded. Of 264 answers, 117 named the intended task (44.3%) and 13 selected “I am not sure” (4.9%). Each question had a single framing across participants. Differences between question sets cannot isolate a framing effect.

## Run from the repository root

Use the main requirements file. Both commands run offline.

```sh
python scripts/analyze_user_study.py
python scripts/simulate_measured_users.py
```

The first command checks F.1 and F.2 for consistency. The second reconstructs all six Table 17 rows across both predictors and compares the results with [the saved CSV](../results/user_study/measured_user_simulation.csv). Use `--out .replication/measured.csv` to write a separate result.

| Material | Contents |
|---|---|
| [Questionnaire](questionnaire.pdf) | Blank research copy with the practice item, 24 questions, answer options and final questions. The contact and consent fields are omitted. Render with `python scripts/make_questionnaire.py` and pdfLaTeX. |
| [Scenario cards](scenario_cards.csv) | Form B page order, card text, questions, assigned framing, development ID, ambiguity type and intended answer key. Keep the key out of new participant-facing forms. |
| [Aggregate rates](aggregate_response_rates.csv) | F.1 numerators, denominators and exact interval endpoints. Divide `correct` and `unsure` separately by `answers`. Rows for different groupings overlap. |
| [Confusion matrix](confusion_matrix.csv) | F.2 counts by assigned task (row) and answer (column). |
| [Model implementation](../scripts/study_model.py) | Logistic mixed model for authorised analyses on restricted data. |

## Table 17

This calculation uses **56 development targets**, six questions per policy and evidence condition, and a strict relative regret threshold above 0.10. Nested gradient boosting on folds 0–2 estimates the rankings. Evaluation on folds 3–4 supplies the losses. Both predictors use the same policy definitions. Unfitted development targets contribute zero downstream cost.

The simulation uses success probabilities of 54/132 for epistemic, 28/66 for representational and 35/66 for unambiguous targets. For an asked target a correct answer has zero cost. For a wrong answer, including “not sure”, average the costly-choice indicator over other fitted task types and evaluable intended tasks. Multiply by the error probability and add the observed costs for unasked targets. Sum the expectations across C0, C1 and C2 before rounding. Counts in the `questions` column are **per condition**.

| Policy | HGB perfect | HGB measured | AutoGluon perfect | AutoGluon measured |
|---|---:|---:|---:|---:|
| Never ask | 8 | 8.0 | 13 | 13.0 |
| Confidence | 6 | 10.1 | 11 | 13.1 |
| Expected regret | 4 | 7.3 | 9 | 11.5 |

Participants answered scenario questions. They never ran the policies. The uniform error assumption differs from the empirical confusion matrix. The fixed error probabilities in `review_analyses.py` belong to the separate sensitivity experiment in G.11.

## Restricted analysis

Individual responses, participant codes, timestamps, identifying fields and optional written answers are excluded. Group totals cannot reconstruct participant-level uncertainty, paired responses, background characteristics, workload ratings or participant effects.

For an authorised local check, use a CSV outside the checkout containing exactly 11 rows, one per participant, and 24 columns named Q01 through Q24. Map each Form B page to `question_id` before scoring. Each cell contains one of `BINARY`, `MULTICLASS`, `ORDINAL`, `COUNT_REGRESSION`, `CONTINUOUS_REGRESSION` or `UNSURE` in questionnaire option order. No ID column is needed. The script also accepts standard input with `--responses -`.

```sh
python scripts/analyze_user_study.py --responses /private/choices.csv --model --out .replication/study
```

Each interval uses 11 independent participant draws with replacement and retains every answer for a drawn participant. Repeated convolution of the count histogram gives the exact distribution over all 11^11 ordered draws. Bounds are the smallest proportions with cumulative mass of at least 0.025 and 0.975. No seed or finite Monte Carlo sample is involved.

The logistic model uses correct versus incorrect (including unsure), fixed effects for framing and ambiguity type, and crossed participant and item intercepts. Reference categories are plain and unambiguous. The implementation uses a Laplace approximation, profile likelihood intervals and a likelihood-ratio test. The item variance estimate was at the zero boundary.

The planned study had 16–20 participants, two counterbalanced versions and item timings. The realised sample had 11, a single version and no item timings. The eligibility question on recent supervised training was omitted. The archived generator specifies 0–10 on three workload questions and observed values ranged from 1 to 10. The live lower bound remains unverified.
