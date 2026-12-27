# User study and measured-user simulation

Eleven participants completed the same questionnaire. All answered 24 questions in a fixed order after one unscored practice question. Of 264 answers, 117 named the intended task (44.3%) and 13 selected “I am not sure” (4.9%).

Twelve questions used plain wording and twelve added a sentence about the consequences of a wrong choice. Participants identified the intended task in 62 of 132 responses to plain questions and 55 of 132 responses to consequence-framed questions. The two sets covered different datasets, so this comparison cannot isolate a framing effect.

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
| [Scenario cards](scenario_cards.csv) | Question order, card text, questions, assigned framing, development ID, ambiguity type and intended answer key. Keep the key out of new participant-facing materials. |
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

For an authorised local check, use a CSV outside the checkout containing exactly 11 rows, one per participant, and 24 columns named Q01 through Q24. Use [scenario_cards.csv](scenario_cards.csv) to map each question's position (`page`) to its `question_id` before scoring. For example, the first answer belongs in `Q05`. Each cell contains one of `BINARY`, `MULTICLASS`, `ORDINAL`, `COUNT_REGRESSION`, `CONTINUOUS_REGRESSION` or `UNSURE` in questionnaire option order. No ID column is needed. The script also accepts standard input with `--responses -`.

```sh
python scripts/analyze_user_study.py --responses /private/choices.csv --model --out .replication/study
```

Each interval uses 11 independent participant draws with replacement and retains every answer for a drawn participant. Repeated convolution of the count histogram gives the exact distribution over all 11^11 ordered draws. Bounds are the smallest proportions with cumulative mass of at least 0.025 and 0.975. No seed or finite Monte Carlo sample is involved.

The logistic model uses correct versus incorrect (including unsure), fixed effects for framing and ambiguity type, and crossed participant and item intercepts. Reference categories are plain and unambiguous. The implementation uses a Laplace approximation, profile likelihood intervals and a likelihood-ratio test. The item variance estimate was at the zero boundary.

## Departures from the protocol

We planned to recruit 16–20 participants, alternate each item's framing and reverse the question order between successive participants. We also planned to time each response. All 11 participants saw the same wording and order, and we recorded no response times for individual questions.

The questionnaire omitted the eligibility question on recent supervised training. The archived generator specifies 0–10 on three workload questions and observed values ranged from 1 to 10. The live lower bound remains unverified.
