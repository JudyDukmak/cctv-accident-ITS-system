# Human rating v1: results (arms on T2)

Inputs: `results/assistant/rating/human_rating_v1_judy.xlsx`, `human_rating_v1_khawla.xlsx`, `human_rating_v1_KEY.csv` (72 unique steps: Arm 2 hybrid 37, Arm 1b no retrieval 19, Arm 3b keyword OR 16). Rubric: R relevance 0/1/2, C correct 0/1/2, A actionable 0/1, S supported 0/1/2/NA. "Useful step" = R=2 and C=2 and A=1.

## Raters and final labels

- Khawla rated all 72 items. Judy rated 28 items (I001-I029 except I013); the rest are not rated by Judy yet.
- Final label (primary): Khawla's rating for all 72 items. Sensitivity: Judy's rating on the 28 items she rated, Khawla's on the rest.
- Primary unit: unique step (each item counted once). Secondary: weighted by the number of runs the step appeared in.

## Agreement (28 items rated by both)

| criterion | agreement | Cohen's kappa | note |
|---|---|---|---|
| R | 23/28 (82%) | 0.63 | quadratic weighted kappa 0.71 |
| C | 25/28 (89%) | 0.34 | most items are 2 for both raters, so kappa is low despite high agreement |
| A | 26/28 (93%) | 0.81 | |
| S | 27/28 (96%) | 0.93 | |

Items where the raters differ: I001, I010, I014, I016, I017, I020, I021, I023, I024 (to be discussed).

## Results per arm (primary labels)

| | Arm 2 (hybrid, T2) | Arm 1b (no retrieval) | Arm 3b (keyword OR) |
|---|---|---|---|
| unique steps | 37 | 19 | 16 |
| useful (R=2, C=2, A=1) | 20 (54%) | 13 (68%) | 6 (38%) |
| correct (C=2) | 30 (81%) | 15 (79%) | 13 (81%) |
| wrong or unsafe (C=0) | 2 (5%) | 2 (11%) | 2 (12%) |
| supported by quote (S=2) | 28/36 | not applicable | 13/16 |
| useful, run-weighted | 32/56 (57%) | 36/54 (67%) | 17/42 (40%) |
| useful, sensitivity labels | 21 (57%) | 15 (79%) | 6 (38%) |

### By question kind

| | Arm 2 incident reports | Arm 2 procedures | Arm 1b incident reports | Arm 1b procedures | Arm 3b incident reports | Arm 3b procedures |
|---|---|---|---|---|---|---|
| steps | 15 | 22 | 7 | 12 | 4 | 12 |
| useful | 4 (27%) | 16 (73%) | 7 (100%) | 6 (50%) | 2 (50%) | 4 (33%) |
| not an instruction (A=0) | 11 | 2 | 0 | 0 | 1 | 3 |
| wrong or unsafe (C=0) | 0 | 2 | 0 | 2 | 0 | 2 |
| questions with at least one useful step | 2/6 | 10/12 | 6/6 | 6/12 | 2/4 | 4/11 |

## Reading

- Procedure questions: hybrid retrieval gives the most useful steps (73% vs 50% without retrieval and 33% with keyword search; 10/12 questions vs 6/12 and 4/11).
- Incident reports: hybrid retrieval is weakest. 11 of its 15 steps are descriptive sentences copied from the passages (for example "Field verification by on-site responders"), not instructions. Without retrieval the model writes the instruction "verify the event on the CCTV feed", which the raters judged relevant and correct.
- Wrong or unsafe steps are rare in every arm (2 each). Arm 1b's include invented details (a 300-500 m sign distance; physical barriers at the crash zone).
- Inference: the incident-report weakness comes from the quote rule (the step must use the quote's own words) combined with retrieved passages that describe verification instead of prescribing it.

## Limitations

- Arm 1b items have no quote, so raters could tell them apart (not fully blind). Arm 2 vs Arm 3b is blind.
- 44 of 72 items have one rater only; kappa uses 28 items.
- Greedy runs: many steps repeat across runs; the unique-step unit is used.
- 19 questions from sets seen during development.
