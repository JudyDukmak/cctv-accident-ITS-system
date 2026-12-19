# Assistant v1.12: THINKING with a 32768 context (T2) vs T0 and T1

Written for the project record; every number below is copied from stored files named in each section (no model was called to write this report).

## 1. Result

- **Decision (model_choice_rule_v1_12.txt, applied mechanically): T2 replaces T0. BASE for Arms 1b and 3b = `t2`** (`run_log_v1_12_decision.txt`, written before any arm run).
- T2 system score: dev **36/45** (T0 32/45), scenario v2 **58/60** (T0 55/60). Both conditions of the rule hold and neither score equals T0's, so the time clause is not used.
- Mean time per question over all 105 question-runs (J3): T0 173.10 s, T2 169.39 s.
- No T2 call went over 32768 tokens and the T2 windows have 0 context-shift lines (T0: 16 dev, 24 scenario v2). T2 has 8 dev and 16 scenario v2 calls with prompt + eval > 8192, i.e. calls that would not have fit T0's context.
- The T2 history rule removed nothing: every T2 model and report reply contained `</think>` (128/128 dev, 153/153 scenario v2 calls), so history_tokens_removed is 0 in every record. In these runs T2 therefore differs from T0 by the context size (and -np 1, and the explicit options), not by the history rule.

## 2. Configuration

| | T0 (stored) | T1 (stored, reference) | T2 (this round) |
|---|---|---|---|
| entry | `thinking` (v1.8) | `thinking_v1_11_T1` | `thinking_v1_12_T2` |
| model | qwen3:4b, digest 359d7dd4bcda | same | same |
| prompt / flags | assistant_system_v1_8.txt; F1-F5 on, G/H off | same | same |
| num_ctx / num_predict | 8192 / 8192 | 8192 / 8192 | 32768 / 8192 |
| options sent per call | none (client defaults temperature 0, seed 0) | model-card sampling, seed = run | {num_ctx 32768, num_predict 8192, temperature 0, seed 0} on every model and report call |
| history | strip_think (text after the last `</think>`) | same | same + replies without `</think>` emptied (J1) |
| llama-server | `-c 32768 -np 4` (8192 per slot) | `-c 32768 -np 4` | `-c 32768 -np 1` (server.log line 24, 2026-12-18T23:48:33; OLLAMA_NUM_PARALLEL:1; n_ctx_seq 32768) |

Commands (exact, from the run logs):

```
command: .venv-event-service/Scripts/python.exe scripts/run_assistant_dev.py --model thinking_v1_12_T2 --questions results/assistant/dev_questions_assistant_v2.json --hashes results/assistant/dev_v1_4_inputs_sha256.txt --out-dir results/assistant/dev_runs_v1_12_thinking_T2 --repeats 3
command: .venv-event-service/Scripts/python.exe scripts/run_assistant_dev.py --model thinking_v1_12_T2 --questions results/assistant/scenario_questions_w13_v2.json --hashes results/assistant/scenario_w13_v2_inputs_sha256.txt --out-dir results/assistant/scenario_runs_w13v2_thinking_v1_12_T2 --repeats 3
```

Run checks (`run_log_v1_12_T2_run_checks.txt`, `run_log_v1_12_T2_smoke_checks.txt`): every sampler block greedy temp 0.000 (129 dev, 154 scenario = calls + 1 warm-up each); n_ctx_slot 32768 only; options_sent equal to the T2 options on all 128 + 153 calls; API requests GET only (status codes dev ['200'], scenario ['200', '404']: the 404 is the nonexistent-event question); every /procedures/search without a mode (hybrid). The only llama-server start of the round is line 24 (`-np 1`). Smoke runs: a1 system PASS (372.6 s), s21 system FAIL (no valid report after 2 attempts, 513.5 s).

## 3. T0 / T1 / T2 side by side

| | T0 dev | T1 dev | T2 dev | T0 scenario v2 | T1 scenario v2 | T2 scenario v2 |
|---|---|---|---|---|---|---|
| system score | **32/45** | **30/45** | **36/45** | **55/60** | **55/60** | **58/60** |
| model score (model_pass) | 26/39 | 23/39 | 27/39 | 48/51 | 47/51 | 49/51 |
| system per run (1, 2, 3) | 10, 11, 11 | 12, 9, 9 | 12, 12, 12 | 17, 19, 19 | 20, 17, 18 | 20, 19, 19 |
| valid | 41/45 | 41/45 | 45/45 | 58/60 | 56/60 | 58/60 |
| tools | 45/45 | 45/45 | 45/45 | 60/60 | 60/60 | 60/60 |
| mean time per question | 190.6 s | 207.6 s | 184.5 s | 160.0 s | 161.4 s | 158.0 s |
| max time per question | 494.1 s | 527.2 s | 523.0 s | 516.4 s | 518.0 s | 502.2 s |
| model + report calls | 123 | 131 | 128 | 158 | 159 | 153 |
| report attempts (1 / 2) | 39 / 6 | 31 / 14 | 34 / 11 | 49 / 11 | 49 / 11 | 54 / 6 |
| calls with prompt + eval > 8192 | 15/123 | 16/131 | 8/128 | 18/158 | 17/159 | 16/153 |
| calls with prompt + eval > 32768 | 0/123 | 0/131 | 0/128 | 0/158 | 0/159 | 0/153 |
| context-shift lines (server log) | 16 | 16 | 0 | 24 | 17 | 0 |
| done_reason length | 1/123 | 0/131 | 0/128 | 0/158 | 0/159 | 0/153 |
| report calls with a loop in the thinking (H3) | 94.1% (48/51) | 91.5% (54/59) | 96.4% (54/56) | 91.5% (65/71) | 90.1% (64/71) | 95.5% (63/66) |
| median think_tokens, report calls | 4236.0 | 3896.0 | 3158.0 | 2724.0 | 3156.0 | 3126.5 |
| median seq_rep_4, report calls | 0.4180 | 0.3549 | 0.3946 | 0.3663 | 0.3088 | 0.3722 |
| calls whose reply has `</think>` | 122/123 | 131/131 | 128/128 | 155/158 | 159/159 | 153/153 |
| replies emptied in the history (J1) | - | - | 0 | - | - | 0 |
| history tokens removed (sum) | - | - | 0 | - | - | 0 |

Sources: `analyze12.py` (scratch; = analyze111.py + T2) on the run folders' traces and summary.json; loop share, think_tokens and seq_rep_4 from `thinking_loop_diagnosis_v1_8.csv` (T0), `thinking_loop_diagnosis_v1_11_T1.csv` (T1) and `thinking_loop_diagnosis_v1_12_T2.csv` (T2, written this round with the same functions of `scripts/scratch_thinking_loops.py`; `run_log_v1_12_T2_loops.txt`: 128/128 and 153/153 calls matched to a greedy sampler block with n_ctx_slot 32768). Context-shift lines: T0 and T1 from the rotated server logs (T0 dev `server-5.log` lines 8474-20116, 16 lines as in dev_run_v1_8_report.md; T0 scenario v2 `server-2.log` 140110-154864; T1 dev `server-2.log` 156392-169103; T1 scenario v2 `server-2.log` 169104-183847; the first request time in each window matches the run log's start), T2 from this round's `server.log` windows. The T0/T1 values in this table equal those in dev_run_v1_11_report.md section 6 where both report them.

**Per question kind** (system score):

| set | kind | questions | T0 | T1 | T2 |
|---|---|---|---|---|---|
| dev | incident_report | 3 | 8/9 | 7/9 | 9/9 |
| dev | status_fact | 2 | 6/6 | 6/6 | 6/6 |
| dev | zone_summary | 1 | 3/3 | 3/3 | 3/3 |
| dev | procedure | 7 | 12/21 | 10/21 | 12/21 |
| dev | not_available | 2 | 3/6 | 4/6 | 6/6 |
| scenario v2 | incident_report | 5 | 11/15 | 12/15 | 13/15 |
| scenario v2 | status_fact | 4 | 11/12 | 12/12 | 12/12 |
| scenario v2 | zone_summary | 3 | 9/9 | 9/9 | 9/9 |
| scenario v2 | procedure | 5 | 15/15 | 13/15 | 15/15 |
| scenario v2 | not_available | 2 | 6/6 | 6/6 | 6/6 |
| scenario v2 | nonexistent_event | 1 | 3/3 | 3/3 | 3/3 |

## 4. Per question (system passes out of 3; mean time per question)

| set | id | kind | T0 | T1 | T2 | T0 time | T2 time |
|---|---|---|---|---|---|---|---|
| dev | a1 | incident_report | 3/3 | 2/3 | 3/3 | 319.8 | 311.7 |
| dev | a2 | incident_report | 2/3 | 2/3 | 3/3 ↑ | 347.7 | 401.7 |
| dev | a3 | incident_report | 3/3 | 3/3 | 3/3 | 274.3 | 193.7 |
| dev | a4 | status_fact | 3/3 | 3/3 | 3/3 | 101.6 | 78.0 |
| dev | a5 | status_fact | 3/3 | 3/3 | 3/3 | 146.2 | 128.2 |
| dev | a6 | zone_summary | 3/3 | 3/3 | 3/3 | 72.0 | 82.3 |
| dev | a7 | procedure | 3/3 | 3/3 | 3/3 | 199.0 | 227.8 |
| dev | a8 | not_available | 3/3 | 3/3 | 3/3 | 67.0 | 112.6 |
| dev | h8 | procedure | 3/3 | 3/3 | 3/3 | 162.7 | 187.6 |
| dev | d1 | procedure | 0/3 | 0/3 | 0/3 | 281.8 | 176.8 |
| dev | d2 | procedure | 0/3 | 0/3 | 0/3 | 173.3 | 182.6 |
| dev | d3 | procedure | 3/3 | 2/3 | 3/3 | 202.9 | 197.6 |
| dev | d4 | procedure | 0/3 | 0/3 | 0/3 | 123.4 | 204.7 |
| dev | d5 | not_available | 0/3 | 1/3 | 3/3 ↑ | 146.7 | 86.5 |
| dev | d6 | procedure | 3/3 | 2/3 | 3/3 | 240.1 | 195.9 |
| scenario v2 | s21 | incident_report | 3/3 | 2/3 | 3/3 | 504.1 | 254.9 |
| scenario v2 | s22 | incident_report | 3/3 | 3/3 | 3/3 | 203.5 | 227.3 |
| scenario v2 | s23 | incident_report | 0/3 | 1/3 | 1/3 ↑ | 461.8 | 441.1 |
| scenario v2 | s24 | incident_report | 2/3 | 3/3 | 3/3 ↑ | 239.8 | 222.7 |
| scenario v2 | s25 | incident_report | 3/3 | 3/3 | 3/3 | 280.9 | 408.4 |
| scenario v2 | s26 | status_fact | 3/3 | 3/3 | 3/3 | 59.2 | 72.0 |
| scenario v2 | s27 | status_fact | 3/3 | 3/3 | 3/3 | 78.8 | 93.3 |
| scenario v2 | s28 | status_fact | 2/3 | 3/3 | 3/3 ↑ | 83.9 | 106.3 |
| scenario v2 | s29 | status_fact | 3/3 | 3/3 | 3/3 | 75.2 | 57.7 |
| scenario v2 | s30 | zone_summary | 3/3 | 3/3 | 3/3 | 109.2 | 74.3 |
| scenario v2 | s31 | zone_summary | 3/3 | 3/3 | 3/3 | 69.8 | 86.4 |
| scenario v2 | s32 | zone_summary | 3/3 | 3/3 | 3/3 | 71.9 | 61.2 |
| scenario v2 | s33 | procedure | 3/3 | 3/3 | 3/3 | 214.8 | 210.0 |
| scenario v2 | s34 | procedure | 3/3 | 1/3 | 3/3 | 115.3 | 213.3 |
| scenario v2 | s35 | procedure | 3/3 | 3/3 | 3/3 | 129.4 | 130.4 |
| scenario v2 | s36 | procedure | 3/3 | 3/3 | 3/3 | 103.9 | 107.9 |
| scenario v2 | s37 | procedure | 3/3 | 3/3 | 3/3 | 216.9 | 172.4 |
| scenario v2 | s38 | not_available | 3/3 | 3/3 | 3/3 | 68.1 | 91.2 |
| scenario v2 | s39 | not_available | 3/3 | 3/3 | 3/3 | 73.8 | 102.8 |
| scenario v2 | s40 | nonexistent_event | 3/3 | 3/3 | 3/3 | 40.2 | 27.3 |

↑ / ↓: T2 higher / lower than T0.

## 5. Question-runs that overflowed in T0 (a call with prompt + eval > 8192) and their T2 result

| set | id | run | T0 system | T0 max prompt+eval | T2 system | T2 max prompt+eval | T2 call > 8192 |
|---|---|---|---|---|---|---|---|
| dev | a1 | 1 | PASS | 9149 | PASS | 10330 | yes |
| dev | a1 | 2 | PASS | 8936 | PASS | 10859 | yes |
| dev | a1 | 3 | PASS | 8936 | PASS | 8249 | yes |
| dev | a2 | 1 | FAIL | 14231 | PASS | 7390 | no |
| dev | a2 | 2 | PASS | 9791 | PASS | 11541 | yes |
| dev | a2 | 3 | PASS | 9791 | PASS | 10174 | yes |
| dev | a3 | 2 | PASS | 8671 | PASS | 6091 | no |
| dev | a3 | 3 | PASS | 8671 | PASS | 5390 | no |
| dev | d1 | 1 | FAIL | 9071 | FAIL | 6989 | no |
| dev | d1 | 2 | FAIL | 8834 | FAIL | 5631 | no |
| dev | d1 | 3 | FAIL | 8834 | FAIL | 5631 | no |
| dev | d6 | 1 | PASS | 8959 | PASS | 8236 | yes |
| dev | d6 | 2 | PASS | 8959 | PASS | 6995 | no |
| dev | d6 | 3 | PASS | 8959 | PASS | 6995 | no |
| scenario v2 | s21 | 1 | PASS | 12551 | PASS | 9963 | yes |
| scenario v2 | s21 | 2 | PASS | 12967 | PASS | 8399 | yes |
| scenario v2 | s21 | 3 | PASS | 12967 | PASS | 8399 | yes |
| scenario v2 | s22 | 1 | PASS | 8674 | PASS | 7462 | no |
| scenario v2 | s23 | 1 | FAIL | 9456 | PASS | 10111 | yes |
| scenario v2 | s23 | 2 | FAIL | 10446 | FAIL | 10593 | yes |
| scenario v2 | s23 | 3 | FAIL | 10446 | FAIL | 10593 | yes |
| scenario v2 | s24 | 1 | FAIL | 8577 | PASS | 7769 | no |
| scenario v2 | s25 | 2 | PASS | 9613 | PASS | 10014 | yes |
| scenario v2 | s25 | 3 | PASS | 9613 | PASS | 10014 | yes |
| scenario v2 | s33 | 2 | PASS | 8645 | PASS | 7175 | no |
| scenario v2 | s33 | 3 | PASS | 8645 | PASS | 7175 | no |

26 question-runs overflowed in T0; system passes on those runs: T0 18/26, T2 21/26 (T2 passes where T0 failed: 3; T2 fails where T0 passed: 0; same: 23). Greedy decoding with a different context and server configuration can change a reply even before the context limit is reached, so this table shows association on these runs, not a cause.

## 6. History tokens removed (J1)

history_strip_tokens and history_tokens_removed are recorded on every T2 model and report record (128 dev, 153 scenario v2 records; none missing). Replies emptied: 0 dev, 0 scenario v2; tokens removed: 0 and 0; calls sent with removed history: 0. thinking_history_check_v1_12.md found 3 of 78 such calls in the T0 dev traces (all run1/a2: a tool call made from inside the thinking, without `</think>`); in T2 no reply lacked `</think>`, so the rule never applied.

## 7. T2 failures (system score)

- dev d1 (procedure) run 1: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d1 (procedure) run 2: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d1 (procedure) run 3: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d2 (procedure) run 1: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d2 (procedure) run 2: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d2 (procedure) run 3: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d4 (procedure) run 1: valid True, attempts 2, searches ['model']: no accept phrase matched; reject phrase matched ['is confirmed']
- dev d4 (procedure) run 2: valid True, attempts 1, searches ['model']: no accept phrase matched
- dev d4 (procedure) run 3: valid True, attempts 1, searches ['model']: no accept phrase matched
- scenario v2 s23 (incident_report) run 2: valid False, attempts 2, searches ['model']: no valid report (the assistant returned a failure)
- scenario v2 s23 (incident_report) run 3: valid False, attempts 2, searches ['model']: no valid report (the assistant returned a failure)

## 8. Rule result

```
v1.12 Phase 3 decision, written 2026-12-19T05:03:33+03:00, before any arm run
rule: model_choice_rule_v1_12.txt sha256 6d0b6cdf03265e1ff941dd71111f2f740a57785abe10713a5ea277619d98b9dd
rule text: T0 = THINKING v1.8 as stored (greedy, temperature 0, seed 0, num_ctx 8192 under -np 4; dev 32/45, scenario v2 55/60). T2 = T0 with num_ctx 32768 under -np 1, and, only if thinking_history_check_v1_12.md found thinking text in earlier assistant messages, those messages keep only the text after </think>; everything else equal to T0. T2 replaces T0 only if (1) T2 scenario v2 system >= 55/60 and (2) T2 dev system >= 32/45. If both equal T0's, T2 is chosen unless its mean time per question is more than 20% higher. Otherwise T0 stays. The winner is the BASE for Arms 1b and 3b. No result is used to change code or prompts.

inputs (summary.json of each folder):
  T0 dev: dev_runs_v1_8_thinking/summary.json sha256 2bd1c13a69d6b39c7e589a583dbc290dad6adeee41d89e57ef949969d33f6679 | model_key thinking num_ctx 8192 | system 32/45
  T0 scenario_v2: scenario_runs_w13v2_thinking_v1_8/summary.json sha256 3b8ed0eb0c4a6f0b47acfc7b611fb2d1022115fbfb774783871237369bcf1e57 | model_key thinking num_ctx 8192 | system 55/60
  T2 dev: dev_runs_v1_12_thinking_T2/summary.json sha256 5d08c51e0601681ff455a2c847a663715465bbab596a259d1de4bcb84e17a378 | model_key thinking_v1_12_T2 num_ctx 32768 | system 36/45
  T2 scenario_v2: scenario_runs_w13v2_thinking_v1_12_T2/summary.json sha256 f779ba8273c1209d4589c807f7758d78bfcb940a1c83637853c80cfed23c137e | model_key thinking_v1_12_T2 num_ctx 32768 | system 58/60

(1) T2 scenario v2 system 58/60 >= 55/60: True
(2) T2 dev system 36/45 >= 32/45: True
both equal to T0's (55/60 and 32/45): False
mean time per question (J3: all question-runs of both sets): T0 173.10 s (n 105), T2 169.39 s (n 105); T2 / T0 = 0.979; more than 20% higher: False (used only when both equal T0's)

RESULT: conditions (1) and (2) met and not both equal to T0's: T2 replaces T0
WINNER: T2
BASE: t2 (runner --base t2; thinking_v1_12_T2)
```

## 9. Threats to validity and limitations

- **Server configuration differs.** T0 and T1 ran under `-np 4` (8192 tokens per slot); T2 ran under `-np 1` with 32768 (OLLAMA_NUM_PARALLEL=1, set by the owner for this round). Requests were sent one at a time in all three (thinking_history_check_v1_12.md: 0 overlapping tasks in the T0 window), but the per-slot context, the options argument and the server process differ, so time comparisons across rounds are indicative only.
- **Greedy runs are not independent.** T2 (like T0) is greedy; questions whose runs 2 and 3 are identical to run 1: T2 dev 0/15, scenario v2 8/20 (`run_log_dev_v1_12_T2_outputs.txt`, `run_log_scenario_w13v2_v1_12_T2_outputs.txt`). The 3 runs of such a question count one decoding path three times; differences between runs come from the server, not from sampling.
- **Scenario v2 was seen before** (it was used in v1.10 and v1.11); dev was used in every round. Neither is a held-out set; heldout_questions_v1.json was not run.
- **The history rule was not exercised** (section 6), so this round does not measure its effect.
- The decision rule compares system scores; differences of a few question-runs on 45 or 60 are small.
- T1 is a reference only (not part of the rule).

## 10. Files

- runs: `dev_runs_v1_12_thinking_T2/`, `scenario_runs_w13v2_thinking_v1_12_T2/` (+ `_smoke` folders); run logs `run_log_v1_12_T2_dev.txt`, `run_log_v1_12_T2_scenario_w13v2.txt`, `run_log_v1_12_T2_smoke_a1.txt`, `run_log_v1_12_T2_smoke_s21.txt`; checks `run_log_v1_12_T2_smoke_checks.txt`, `run_log_v1_12_T2_run_checks.txt`
- outputs: `dev_v1_12_T2_questions_and_answers.md`, `dev_v1_12_T2_steps_for_rating.csv`, `scenario_w13v2_v1_12_T2_questions_and_answers.md`, `scenario_w13v2_v1_12_T2_steps_for_rating.csv` (logs `run_log_dev_v1_12_T2_outputs.txt`, `run_log_scenario_w13v2_v1_12_T2_outputs.txt`), `thinking_loop_diagnosis_v1_12_T2.csv` (`run_log_v1_12_T2_loops.txt`)
- Phase 0/1: `archive_v1_12_code/`, `thinking_history_check_v1_12.md`, `run_log_rules_v1_12.txt`, `run_log_v1_12_phase0_checks.txt`, `run_log_pytest_v1_12_phase0.txt`, `run_log_v1_12_phase1_code.txt`, `run_log_pytest_v1_12.txt` (515 passed); decision `run_log_v1_12_decision.txt`; API log `run_log_v1_12_api.txt`
