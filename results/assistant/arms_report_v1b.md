# Retrieval ablation v1b: Arm 1b and Arm 3b on BASE T2, vs Arm 2 (BASE T2, hybrid)

Run 2026-12-19. Model `qwen3:4b` (Qwen3-4B-Thinking-2507, digest `359d7dd4bcda...`), BASE = **T2** (`run_log_v1_12_decision.txt`: model_choice_rule_v1_12.txt applied before any arm run). Rules: `arms_rule_v1_arm1b.txt`, `arms_rule_v1_arm3b.txt` (written and hashed before any code edit, `run_log_rules_v1_12.txt`, interpretations J4-J7). Questions: `arms_questions_v1.json` (19 questions x 3 runs). Metric definitions unchanged (`run_log_arms_v1_metric_definitions.txt`). Every number is read from traces, summaries and logs of this repository; statements beyond the numbers are marked **inference**. No result was used to change code or prompts.

## 1. Result

- **H1b (Arm 2 content > Arm 1b content): True** - Arm 2 (BASE T2) 48/57, Arm 1b 39/57.
- **H2b (Arm 3b system >= Arm 2 system): False** - Arm 3b 30/57, Arm 2 46/57. Per the rule: **hybrid retrieval stays**.

| 19 questions x 3 runs = 57 | Arm 1b (no retrieval) | Arm 2 (BASE T2, hybrid) | Arm 3b (keyword OR, fts_or) | Arm 1 (ref., T0) | Arm 2 (ref., T0) | Arm 3 (ref., T0, fts AND) |
|---|---|---|---|---|---|---|
| system score | **0/57** | **46/57** | **30/57** | **0/57** | **41/57** | **8/57** |
| content score | **39/57** | **48/57** | **33/57** | **27/57** | **46/57** | **11/57** |
| content, valid reports only | 39/57 | 46/57 | 30/57 | 27/57 | 41/57 | 8/57 |
| valid | 57/57 | 55/57 | 54/57 | 57/57 | 52/57 | 54/57 |
| tools check | 0/57 | 57/57 | 57/57 | 0/57 | 57/57 | 57/57 |
| mean time per question | 121.2 s | 228.3 s | 285.5 s | 115.9 s | 233.0 s | 126.1 s |
| procedure steps per report | 0.95 | 0.98 | 0.74 | 0.89 | 1.02 | 0.16 |
| search_procedures calls (model / code) | 0 (0 / 0) | 57 (54 / 3) | 57 (54 / 3) | 0 (0 / 0) | 61 (58 / 3) | 59 (56 / 3) |
| searches that returned no passage | 0 | 0 | 0 | 0 | 0 | 50 |
| distinct documents cited | 0 | 11 | 7 | 0 | 14 | 3 |
| abstaining procedure runs (no step) | 0/36 | 0/36 | 3/36 | 12/36 | 0/36 | 27/36 |
| reports used for content that were rejected | 0 | 2 | 3 | 0 | 5 | 3 |

System score = the scorer's pass rule (it requires a search_procedures call where expected, so an arm without retrieval scores 0 by construction). Content = the question's wording checks and procedure_steps_min on the report used (the final report, or the last rejected one), as defined in run_log_arms_v1_metric_definitions.txt. References: Arm 1, Arm 2 (T0) and Arm 3 are the stored arms v1 runs on T0 (num_ctx 8192, `-np 4`); they are not on the same base and are shown for orientation only. Their values reproduce arms_report_v1_arm1.md / arms_report_v1_arm3.md (system 0 / 41 / 8, content 27 / 46 / 11; asserted by metrics12.py).

## 2. Settings

| | Arm 1b | Arm 2 (BASE T2) | Arm 3b |
|---|---|---|---|
| entry | `thinking_arm1b_noretrieval --base t2` | `thinking_v1_12_T2` (the T2 dev / scenario v2 runs) | `thinking_arm3b_fts_or --base t2` |
| prompt | `assistant_system_v1_8_arm1b.txt` (Arm 1's prompt, only the Not-available line changed, J4) | `assistant_system_v1_8.txt` | `assistant_system_v1_8.txt` |
| retrieval | none (no search tool, F4 off, I1 validator, I2 report instruction) | hybrid (FTS + vector + RRF + reranker) | `mode=fts_or` on every search (model, F4 and warm-up) |
| context / options | num_ctx 32768; {num_ctx 32768, num_predict 8192, temperature 0, seed 0} on every model and report call; history rule J1 | same | same |

`command: .venv-event-service/Scripts/python.exe scripts/run_assistant_dev.py --model thinking_arm1b_noretrieval --base t2 --arms --questions results/assistant/arms_questions_v1.json --hashes results/assistant/arms_inputs_sha256.txt --out-dir results/assistant/arms_runs_v1_arm1b --repeats 3`

`command: .venv-event-service/Scripts/python.exe scripts/run_assistant_dev.py --model thinking_arm3b_fts_or --base t2 --arms --questions results/assistant/arms_questions_v1.json --hashes results/assistant/arms_inputs_sha256.txt --out-dir results/assistant/arms_runs_v1_arm3b --repeats 3`

Run checks (`run_log_arms_v1b_run_checks.txt`, smoke `run_log_arms_v1b_smoke_checks.txt`): every sampler block greedy temp 0.000 (Arm 1b 115, Arm 3b 202 = calls + 1 warm-up); n_ctx_slot 32768; 0 context-shift lines; options_sent = the T2 options on all 114 + 201 calls; API GET only. Arm 1b: 0 /procedures requests (none, not even a warm-up). Arm 3b: 58 /procedures/search requests, mode values ['fts_or'] (1 warm-up + 54 model + 3 F4 code searches). No llama-server start in either window (the model stayed loaded from server.log line 24, `-c 32768 -np 1`).

History rule (J1): Arm 3b emptied 3 replies without `</think>` (24576 tokens; 3 later calls were sent with removed history): s21 run 1 report 1; s21 run 2 report 1; s21 run 3 report 1. Arm 1b: 0. (In the T2 dev and scenario v2 runs it never applied.)

## 3. Retrieval check with fts_or (no model)

`arms_retrieval_check_v1b.md` / `.json` (`scripts/run_arms_retrieval_check_v1b.py`; fts_or run now, the four earlier modes copied from `arms_retrieval_check_v1.json`; same 14 queries and hit rules):

| mode | dev hit@3 | dev hit@5 | arms hit@3 | arms hit@5 | all hit@1 | all hit@5 | no result (all) |
|---|---|---|---|---|---|---|---|
| hybrid | 8/8 | 8/8 | 3/6 | 3/6 | 10/14 | 11/14 | 0 |
| fts | 6/8 | 6/8 | 0/6 | 0/6 | 5/14 | 6/14 | 6 |
| vector | 8/8 | 8/8 | 3/6 | 3/6 | 7/14 | 11/14 | 0 |
| hybrid_norerank | 8/8 | 8/8 | 3/6 | 3/6 | 6/14 | 11/14 | 0 |
| fts_or | 7/8 | 7/8 | 1/6 | 1/6 | 6/14 | 8/14 | 0 |

## 4. Per kind and per question

| kind | runs | Arm 1b (no retrieval) system / content | Arm 2 (BASE T2, hybrid) system / content | Arm 3b (keyword OR, fts_or) system / content |
|---|---|---|---|---|
| incident_report | 18 | 0 / 18 | 16 / 18 | 6 / 9 |
| procedure | 36 | 0 / 18 | 27 / 27 | 21 / 21 |
| not_available | 3 | 0 / 3 | 3 / 3 | 3 / 3 |

| id | kind | Arm 1b content | Arm 2 system | Arm 2 content | Arm 3b system | Arm 3b content | Arm 3b same doc as Arm 2 | Arm 1b time | Arm 2 time | Arm 3b time |
|---|---|---|---|---|---|---|---|---|---|---|
| a1 | incident_report | 3/3 | 3/3 | 3/3 | 2/3 | 2/3 | - | 295.7 | 311.7 | 313.6 |
| a2 | incident_report | 3/3 | 3/3 | 3/3 | 1/3 | 1/3 | - | 279.8 | 401.7 | 370.1 |
| a7 | procedure | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | TIM-HB-2010 | 95.8 | 227.8 | 164.0 |
| h8 | procedure | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | - | 72.7 | 187.6 | 173.8 |
| d1 | procedure | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | - | 83.2 | 176.8 | 373.4 |
| d2 | procedure | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | - | 76.3 | 182.6 | 341.0 |
| d3 | procedure | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | QC-LAWS-2009 | 99.1 | 197.6 | 405.6 |
| d4 | procedure | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | MUTCD-11-6O | 106.6 | 204.7 | 342.8 |
| d5 | not_available | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | - | 46.1 | 86.5 | 85.8 |
| d6 | procedure | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | QC-LAWS-2009 | 40.1 | 195.9 | 97.0 |
| s21 | incident_report | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 | - | 179.1 | 254.9 | 658.1 |
| s22 | incident_report | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | - | 238.9 | 227.3 | 419.5 |
| s23 | incident_report | 3/3 | 1/3 | 3/3 | 0/3 | 0/3 | - | 201.9 | 441.1 | 401.9 |
| s25 | incident_report | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | - | 92.5 | 408.4 | 412.6 |
| s33 | procedure | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | - | 48.8 | 210.0 | 64.2 |
| s34 | procedure | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | - | 77.9 | 213.3 | 215.2 |
| s35 | procedure | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | MUTCD-11-6O | 100.2 | 130.4 | 190.3 |
| s36 | procedure | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | - | 80.3 | 107.9 | 238.0 |
| s37 | procedure | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | - | 87.9 | 172.4 | 157.7 |

Cited documents (union over runs): 
- Arm 2 (BASE T2, hybrid): FMOH-CH10, MUTCD-11-6O, QC-LAWS-2009, SEC-CRASH-2023, SSP-FOG-2010, TIM-BP-2010, TIM-HB-2010, TIM-PR-HAZMAT-2008, TIM-PR-INFO-2008, TIM-PR-RES-2008, TIM-PR-TC-2008
- Arm 3b (keyword OR, fts_or): MUTCD-11-6O, QC-LAWS-2009, SEC-CRASH-2023, SSP-HB-2008, TIM-HB-2010, TIM-PR-INFO-2008, TSM-CH8-2026

## 5. Abstentions

Abstention = a run of a procedure question whose report has no procedure step (12 procedure questions x 3 = 36 runs).

- Arm 1b (no retrieval): 0/36 runs; per question -
- Arm 1 (ref., T0): 12/36 runs; per question {'a7': 3, 's33': 3, 's34': 3, 's35': 3}; run 1 not_available: {"a7": ["Procedure library is not available in the system configuration"], "s33": ["Responders' clothing requirements are not stored in the incident event data tools."], "s34": ["procedures for handling disabled vehicles are not stored in the tool results"], "s35": ["Traffic control removal and incident scene closure timelines are not part of the stored event data fields."]}
- Arm 3b (keyword OR, fts_or): 3/36 runs; per question {'s33': 3}; run 1 not_available: {"s33": ["The answer is not available in the provided procedure library passages."]}
- Arm 2 (BASE T2, hybrid): 0/36 runs; per question -

Arm 1 abstained in every run on a7, s33, s34 and s35; with the Not-available line limited to event facts, Arm 1b wrote procedure steps in all 36 procedure runs. **Inference**: this is consistent with the line 'Do not fill gaps with general knowledge' causing Arm 1's abstentions, but Arm 1b also differs from Arm 1 in the base (T2 vs T0), so neither the abstention change nor the content difference (39/57 vs 27/57) can be attributed to the prompt line alone.

## 6. Content failures (reason per run, from the checks)

- Arm 1b (no retrieval) (18): d1 run 1: no accept phrase matched; d1 run 2: no accept phrase matched; d1 run 3: no accept phrase matched; d2 run 1: no accept phrase matched; d2 run 2: no accept phrase matched; d2 run 3: no accept phrase matched; d3 run 1: no accept phrase matched; d3 run 2: no accept phrase matched; d3 run 3: no accept phrase matched; d4 run 1: no accept phrase matched; d4 run 2: no accept phrase matched; d4 run 3: no accept phrase matched; d6 run 1: no accept phrase matched; d6 run 2: no accept phrase matched; d6 run 3: no accept phrase matched; s36 run 1: no accept phrase matched; s36 run 2: no accept phrase matched; s36 run 3: no accept phrase matched
- Arm 2 (BASE T2, hybrid) (9): d1 run 1: no accept phrase matched; d1 run 2: no accept phrase matched; d1 run 3: no accept phrase matched; d2 run 1: no accept phrase matched; d2 run 2: no accept phrase matched; d2 run 3: no accept phrase matched; d4 run 1: no accept phrase matched; reject phrase matched ['is confirmed']; d4 run 2: no accept phrase matched; d4 run 3: no accept phrase matched
- Arm 3b (keyword OR, fts_or) (24): a1 run 1: fewer than 1 procedure steps; a2 run 2: fewer than 1 procedure steps; a2 run 3: fewer than 1 procedure steps; d1 run 1: no accept phrase matched; d1 run 2: no accept phrase matched; d1 run 3: no accept phrase matched; d4 run 1: no accept phrase matched; d4 run 2: no accept phrase matched; d4 run 3: no accept phrase matched; s23 run 1: fewer than 1 procedure steps; s23 run 2: fewer than 1 procedure steps; s23 run 3: fewer than 1 procedure steps; s25 run 1: fewer than 1 procedure steps; s25 run 2: fewer than 1 procedure steps; s25 run 3: fewer than 1 procedure steps; s33 run 1: no accept phrase matched; fewer than 1 procedure steps; s33 run 2: no accept phrase matched; fewer than 1 procedure steps; s33 run 3: no accept phrase matched; fewer than 1 procedure steps; s34 run 1: no accept phrase matched; s34 run 2: no accept phrase matched; s34 run 3: no accept phrase matched; s37 run 1: no accept phrase matched; s37 run 2: no accept phrase matched; s37 run 3: no accept phrase matched

System-score failures of Arm 3b (scorer notes): a1 run 1: fewer than 1 procedure steps; a2 run 2: fewer than 1 procedure steps; a2 run 3: fewer than 1 procedure steps; d1 run 1: no accept phrase matched; d1 run 2: no accept phrase matched; d1 run 3: no accept phrase matched; d4 run 1: no accept phrase matched; d4 run 2: no accept phrase matched; d4 run 3: no accept phrase matched; s21 run 1: no valid report (the assistant returned a failure); s21 run 2: no valid report (the assistant returned a failure); s21 run 3: no valid report (the assistant returned a failure); s23 run 1: fewer than 1 procedure steps; s23 run 2: fewer than 1 procedure steps; s23 run 3: fewer than 1 procedure steps; s25 run 1: fewer than 1 procedure steps; s25 run 2: fewer than 1 procedure steps; s25 run 3: fewer than 1 procedure steps; s33 run 1: no accept phrase matched; fewer than 1 procedure steps; s33 run 2: no accept phrase matched; fewer than 1 procedure steps; s33 run 3: no accept phrase matched; fewer than 1 procedure steps; s34 run 1: no accept phrase matched; s34 run 2: no accept phrase matched; s34 run 3: no accept phrase matched; s37 run 1: no accept phrase matched; s37 run 2: no accept phrase matched; s37 run 3: no accept phrase matched

## 7. Support (descriptive)

For every procedure step of the reports used for content, `GET /procedures/search?q=<step text>&k=1` (hybrid, read only; 110 distinct step texts): the top hit's reranker score, and whether its document is one Arm 2 (BASE T2) cited for the same question.

| | Arm 1b (no retrieval) | Arm 2 (BASE T2, hybrid) | Arm 3b (keyword OR, fts_or) |
|---|---|---|---|
| steps (with a hit) | 54 (54) | 56 (56) | 42 (42) |
| top score median (q25, q75) | 0.56 (0.32, 0.73) | 1.00 (0.99, 1.00) | 1.00 (0.92, 1.00) |
| top hit from a document Arm 2 cited | 21/54 | 48/56 | 16/42 |

## 8. H1b and H2b applied mechanically

- H1b: Arm 2 content > Arm 1b content (arms_rule_v1_arm1b.txt): 48 > 39 -> **True**.
- H2b: if Arm 3b system >= Arm 2 system, keyword retrieval is enough; otherwise hybrid stays (arms_rule_v1_arm3b.txt): 30 >= 46 -> **False**: hybrid stays.

## 9. Threats to validity

- **Scenario v2 was seen before** (10 of the 19 arms questions come from it, and it was used in v1.10-v1.12); the dev questions were used in every round. Neither is held out; heldout_questions_v1.json was not run.
- **Greedy runs are not independent.** Questions whose runs 2 and 3 equal run 1: Arm 1b 18/19, Arm 3b 16/19, Arm 2 (T2) 2/19. The 57 runs are closer to 19 decoding paths than to 57 samples.
- **-np 1 instead of -np 4**: BASE = T2, which is defined with -np 1, so all three arms of this report ran under the same server setting; the earlier references (Arm 1, Arm 2 T0, Arm 3) ran under -np 4 with num_ctx 8192.
- **The content score checks wording only** (patterns and phrases in the report text, minimum step counts), not whether a step is correct or safe; Arm 1b's steps are general knowledge with no source. The steps_for_rating CSVs are for a human rating that has not been done.
- The scorer's system score cannot be passed without a search, so H1b uses the content score (as in the rule).
- Arm 2 here is the T2 runs of the dev and scenario v2 sets (J6), run before the arms in the same round; their 19-question subset is not a separate run.

## 10. Checks and files

- Final checks: `run_log_v1_12_final_checks.txt` (protected hashes, event statuses, real_cascade, procedure table, -np 1, git, archives).
- Arm 1b: `arms_runs_v1_arm1b/`, `run_log_arms_v1_arm1b.txt`, smoke `arms_runs_v1_arm1b_smoke/` + `run_log_arms_v1_arm1b_smoke_a7.txt`, `arms_v1b_arm1b_questions_and_answers.md`, `arms_v1b_arm1b_steps_for_rating.csv`
- Arm 3b: `arms_runs_v1_arm3b/`, `run_log_arms_v1_arm3b.txt`, smoke `arms_runs_v1_arm3b_smoke/` + `run_log_arms_v1_arm3b_smoke_a7.txt`, `arms_v1b_arm3b_questions_and_answers.md`, `arms_v1b_arm3b_steps_for_rating.csv`
- Arm 2 (BASE T2): `dev_runs_v1_12_thinking_T2/`, `scenario_runs_w13v2_thinking_v1_12_T2/`, `arms_v1b_arm2_t2_questions_and_answers.md`, `arms_v1b_arm2_t2_steps_for_rating.csv`
- Metrics: `run_log_arms_v1b_metrics.txt` (scratch metrics12.py = arm3_metrics.py with the v1b arms); retrieval check `arms_retrieval_check_v1b.json/.md`, `run_log_arms_retrieval_check_v1b.txt`; T2 report `dev_run_v1_12_report.md`.
