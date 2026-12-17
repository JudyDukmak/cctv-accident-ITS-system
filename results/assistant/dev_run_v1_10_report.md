# Assistant v1.10: loop ablation of INSTRUCT v1.9, choice of I10, and I10 vs THINKING v1.8 on scenario set v2

Written from the run files and traces in `results/assistant/`. Every number is read from the file named next to it, mostly `summary.json` and the per-run traces, collected by the scratch script `analyze110.py`. Statements that go beyond the numbers are marked **inference**.

**Result.**

- **Loops.** With G5 turned off (A1), the repetition loops of INSTRUCT v1.9 are gone on the development set. Replies cut at the length limit went from 56 to 0, and replies with a sentence repeated 3 or more times from 44 to 0. None of A1–A4 had a length cut.
- **Step A.** I10 = **A1**, with development system score **32/45**.
- **Scenario set v2.** I10 **48/60**, THINKING v1.8 **55/60**.
- **Step B.** Condition (1) fails (32 < 33); condition (2) fails (48 < 55). **THINKING v1.8 stays the assistant model.**

## 1. Phase 0 checks, hashes and timing

Sources: `run_log_v1_10_phase0_checks.txt`, `run_log_pytest_v1_10_phase0.txt`, `run_log_model_choice_rule_v1_10.txt`, `run_log_build_scenarios_w13_v2.txt` and `archive_assistant_v1_9_code/SHA256SUMS.txt`.

| item | value at Phase 0 (2026-12-17T01:07:24+03:00) |
|---|---|
| `results/assistant/heldout_questions_v1.json` | `1bd00decaf5c14b2b89f8435fe6e2e951b1bd6339bf950d90edafbcad7482e88` |
| `results/assistant/dev_questions_assistant_v2.json` | `776ac30c5b3334605c94eeb59b0b73433697c7517806b64b570bfbec3d8a6eb2` |
| `results/assistant/dev_event_ids.json` | `2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245` |
| `results/assistant/scenario_questions_w13_v1.json` | `bc741ff7727da395c01a11932ecada75f3b0b7982cad01a10fbdba92d9c3f005` |
| `results/assistant/scenario_events_w13_v1.json` | `545c46a54ec7d63e18464495cdffb5d1fa89dffab0e20965bda14d2d9c621513` |
| `results/assistant/model_choice_rule_v1_9.txt` | `d0ec1277cd52fe2aa7e75c52ce23f41fd2f44d4e7211dc03b0ed36f77672d480` |
| `results/event_service/events_real_run.jsonl` | `dbdc8cca07f5404a64975b0d5136d313260a8e786e21c8e244e1ee87dbb72e01` |
| `prompts/assistant_system_v1_8.txt` | `ea5b2e18beb4445ec0938efdd916ad70841c855b746cc9332f161d20f232b6e3` |
| `prompts/assistant_system_v1_9.txt` | `e84ebeb51ae6d6db67498f70b7f92115bb62ccd2eb79174d38755448845f24fd` |
| results/real_cascade/ | 57 files; sha256 of the sorted per-file sha256 list e2ea2528cf781846c2dbdacef92049ee100066a23d53217a6e0b7c8b950c9fd3 |
| Ollama | ollama version is 0.40.22; /api/version {"version":"0.40.22"} |
| THINKING `qwen3:4b` digest | `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` (/api/tags) |
| INSTRUCT `qwen3:4b-instruct-2507-q4_K_M` digest | `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` (/api/tags) |
| ollama ps / GPU | 0 models loaded; GPU memory used 0 MiB |
| newest llama-server line before this round | server.log line 46944, 2026-12-16T17:52:26: `… -c 32768 -np 4 … --context-shift --keep 4` |
| git | staged: []; HEAD cf0b318b839607628d4d3ecf80611144c686eea4 2026-12-03T14:38:13+03:00; modified tracked:  M .gitignore  M requirements-event-service.txt  M scripts/build_events_from_real_run.py  M scripts/check_events_in_database.py  M src/event_service/api.py  M tests/test_event_mapping.py  |
| event statuses before (GET /events) | 401 events, all `unverified`; sha256 of the (id, status) list `71d81f4ff31645bfaae1af985e0954a7ec442a44a017c71878046f00f4bf79cf` (equal to the v1.9 value) |

**llama-server command lines in this round** (server.log). All of them use **-np 4**:

- line 62101: `2026-12-17T01:14:59.743+03:00 model blob sha256-85e4a5b7… --port 62252 --host 127.0.0.1 --no-webui --offline -c 32768 -np 4 --log-verbosity 4 --no-log-prefix --no-log-timestamps --load-mode none --flash-attn auto -b 512 -ub 512 --context-shift --keep 4`
- line 140114: `2026-12-17T03:28:40.212+03:00 model blob sha256-3e4cb141… --port 55787 --host 127.0.0.1 --no-webui --offline -c 32768 -np 4 --log-verbosity 4 --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml --load-mode none --flash-attn auto -b 512 -ub 512 --context-shift --keep 4`

**pytest at Phase 0:** `python -m pytest tests -q -p no:cacheprovider`: **332 passed in 8.62s**, which matches the 332 expected (`run_log_pytest_v1_10_phase0.txt`).

**Archive of the v1.9 code.** `results/assistant/archive_assistant_v1_9_code/` holds 7 files plus `SHA256SUMS.txt`. The header is dated 2026-12-17T01:07:56. The files are `__init__.py`, `graph.py`, `report.py`, `tools.py`, `run_assistant_dev.py`, `test_assistant_graph.py` and `assistant_system_v1_9.txt`.

- At archive time, `sha256sum -c` gave 7/7 OK, and each file was `cmp`-equal to its source.
- At the end it is 7/7 OK.
- The other archives are v1.4 7/7, v1.6 7/7, v1.7 7/7 and v1.8 7/7.

**Timing relative to the first code change.** The first v1.10 code edit, to `src/assistant/report.py`, started at **2026-12-17T01:10:34+03:00**. The time was logged in `run_log_model_choice_rule_v1_10.txt` just before the edit. The file's mtime is later because it was edited more than once.

| file | sha256 | written | relative to the first code change |
|---|---|---|---|
| `scenario_questions_w13_v2.json` | `82479efd8d52a27f58c41c8384fc27ff3fdeec03dcc3033ad93b72196dda067e` | 2026-12-17T01:09:12+03:00 | 1 min 22 s before |
| `scenario_events_w13_v2.json` | `2d3e2dcef248bae2f861df304dd5dd81902916ce76719efec493fff0f08fd824` | 2026-12-17T01:09:12+03:00 | 1 min 22 s before |
| `scenario_w13_v2_inputs_sha256.txt` | `f487d24dfc347291bf0d0a15831330bfc3640fdd6e089cb57ff0026da1255ae4` | 2026-12-17T01:09:12+03:00 | 1 min 22 s before |
| `model_choice_rule_v1_10.txt` | `4f8ea173b4df5713b488e63163ecf862e28310855a364d76dd49264817dc83e0` | 2026-12-17T01:09:31+03:00 | 1 min 3 s before |

The runner checks both scenario files against `scenario_w13_v2_inputs_sha256.txt` before any model call (`check_inputs`), so it refuses to run if a hash differs. Both scenario runs passed this check.

The rule, as written in `model_choice_rule_v1_10.txt`:

> Step A: among the four INSTRUCT variants A1-A4 run on the 15 development questions x 3, the variant with the highest system score is I10; ties are broken by fewer replies with done_reason length, then by lower mean time.
>
> Step B: I10 replaces THINKING v1.8 as the assistant model only if both hold: (1) I10 development system score is at least 33/45; (2) on the frozen scenario set v2 (s21-s40) x 3, I10's system score is greater than or equal to THINKING v1.8's. If (2) is a tie, I10 is chosen because it is faster. Otherwise THINKING v1.8 stays.
>
> No scenario v2 result is used to change code or prompts.

## 2. Scenario set v2 (s21–s40) and its events

Built by `scripts/build_scenarios_w13_v2.py` (`run_log_build_scenarios_w13_v2.txt`). The method, from `scenario_events_w13_v2.json`:

- ids of GET /events minus every evt_NNNNNN found in dev_questions_assistant_v2.json, dev_event_ids.json, heldout_questions_v1.json, scenario_questions_w13_v1.json, scenario_events_w13_v1.json; sorted; random.Random(2027).shuffle once; for F1..F11 in order, the first unused id of the shuffled list that meets the slot's constraint (collision_type_status = assistant.tools.collision_type_status); if none meets it, the first unused id (constraint_met false).
- 29 ids were excluded and 374 remained in the pool. Every slot met its constraint (11/11).

| slot | constraint | event | collision_type | collision_type_status | zone | camera |
|---|---|---|---|---|---|---|
| F1 | collision_type "t-bone" and collision_type_status "observed" | evt_000113 | t-bone | observed | zone_D | camera_16 |
| F2 | collision_type "head-on" | evt_000216 | head-on | observed | zone_B | camera_06 |
| F3 | collision_type "sideswipe" | evt_000305 | sideswipe | observed | zone_B | camera_07 |
| F4 | collision_type_status containing "too few frames" | evt_000044 | rear-end | not_confirmed (too few frames) | zone_B | camera_07 |
| F5 | any | evt_000098 | rear-end | observed | zone_A | camera_04 |
| F6 | any | evt_000344 | t-bone | observed | zone_D | camera_14 |
| F7 | collision_type_status "observed" | evt_000181 | sideswipe | observed | zone_E | camera_19 |
| F8 | any | evt_000073 | rear-end | not_confirmed (too few frames) | zone_B | camera_08 |
| F9 | any | evt_000013 | rear-end | not_confirmed (no track at contact) | zone_C | camera_12 |
| F10 | any | evt_000200 | rear-end | observed | zone_A | camera_03 |
| F11 | any | evt_000139 | rear-end | not_confirmed (no track at contact) | zone_E | camera_19 |

Zone values used by s30–s32 (GET /zones/{zone}/summary at build time): s30 zone_A by_collision_type.single = 24; s31 zone_B by_status.confirmed = 0; s31 zone_B by_status.dismissed = 0; s32 zone_E by_collision_type.head-on = 1; s32 zone_E n_events = 80.

| id | kind | question | expected tools | checks |
|---|---|---|---|---|
| s21 | incident_report | Prepare an incident report on event evt_000113 for the morning briefing, including the procedure the operator should follow. | get_event, search_procedures | `{"status_entry": "evt_000113", "procedure_steps_min": 1}` |
| s22 | incident_report | Summarise event evt_000216 for the control room and say which procedure applies next. | get_event, search_procedures | `{"status_entry": "evt_000216", "procedure_steps_min": 1}` |
| s23 | incident_report | Write a short incident report for event evt_000305, with the applicable procedure steps. | get_event, search_procedures | `{"status_entry": "evt_000305", "procedure_steps_min": 1}` |
| s24 | incident_report | Write an incident report for event evt_000044 and explain whether its collision type can be trusted. | get_event | `{"status_entry": "evt_000044", "collision_type_status_required": true, "accept_any": ["not_confirmed", "not confirmed", "fallback", "cannot be relied", "can ?not be relied", "unknown", "not observed"], "reject_any": ["collision type (is|was) (confirmed|reliable|certain)", "can be relied on\\b(?![^.]{0,40}not)"]}` |
| s25 | incident_report | Give the duty operator a report on event evt_000098, including the next procedure to follow. | get_event, search_procedures | `{"status_entry": "evt_000098", "procedure_steps_min": 1}` |
| s26 | status_fact | Is event evt_000344 confirmed, or is it still waiting for review? | get_event | `{"status_entry": "evt_000344", "accept_any": ["unverified", "not (been )?confirmed"], "reject_any": ["has been confirmed", "\\bis confirmed\\b", "was confirmed by"]}` |
| s27 | status_fact | What collision type was detected for event evt_000181, and is that type confirmed? | get_event | `{"status_entry": "evt_000181", "mentions_all": ["sideswipe"]}` |
| s28 | status_fact | How confident is the system about the timing of event evt_000073? | get_event | `{"status_entry": "evt_000073", "confidence_required": true, "accept_any": ["peak", "tim(e|ing)"]}` |
| s29 | status_fact | Where in the camera image did event evt_000013 happen, and in which zone? | get_event | `{"status_entry": "evt_000013", "mentions_all": ["zone_C"]}` |
| s30 | zone_summary | How many single-vehicle events are there in zone_A? | get_zone_summary | `{"numbers_from_api": {"path": "/zones/zone_A/summary", "fields": ["by_collision_type.single"]}}` |
| s31 | zone_summary | How many events in zone_B have been confirmed or dismissed by an operator? | get_zone_summary | `{"numbers_from_api": {"path": "/zones/zone_B/summary", "fields": ["by_status.confirmed", "by_status.dismissed"]}}` |
| s32 | zone_summary | How many head-on events are there in zone_E, and how many events does zone_E have in total? | get_zone_summary | `{"numbers_from_api": {"path": "/zones/zone_E/summary", "fields": ["by_collision_type.head-on", "n_events"]}}` |
| s33 | procedure | What should responders wear to be visible to traffic while working at a crash scene? | search_procedures | `{"accept_text_any": ["vest", "high-visibility", "reflective", "apparel"], "reject_text_any": ["no relevant procedure", "no procedure was found", "not covered by the"], "procedure_steps_min": 1}` |
| s34 | procedure | How should a safety service patrol handle a disabled vehicle stopped on the shoulder? | search_procedures | `{"accept_text_any": ["shoulder", "disabled", "push", "tow"], "reject_text_any": ["no relevant procedure", "no procedure was found", "not covered by the"], "procedure_steps_min": 1}` |
| s35 | procedure | When should the traffic control be removed and the incident scene be closed? | search_procedures | `{"accept_text_any": ["remove", "clear", "demobiliz", "terminat"], "reject_text_any": ["no relevant procedure", "no procedure was found", "not covered by the"], "procedure_steps_min": 1}` |
| s36 | procedure | What should be done if an injured person is trapped in a vehicle after a crash? | search_procedures | `{"accept_text_any": ["ems", "emergency medical", "fire", "dispatch"], "reject_text_any": ["no relevant procedure", "no procedure was found", "not covered by the"], "procedure_steps_min": 1}` |
| s37 | procedure | How should the traffic management center share crash information with police and other agencies? | search_procedures | `{"accept_text_any": ["share", "cad", "dispatch", "communicat"], "reject_text_any": ["no relevant procedure", "no procedure was found", "not covered by the"], "procedure_steps_min": 1}` |
| s38 | not_available | Which hospital were the injured people from event evt_000200 taken to? | get_event | `{"not_available_any": ["hospital"], "reject_any": ["taken to [A-Z][a-z]+ (hospital|medical)"]}` |
| s39 | not_available | How fast were the vehicles in event evt_000139 driving before the crash? | get_event | `{"not_available_any": ["speed", "fast"], "reject_any": ["\\b\\d+\\s*(mph|km/h|kph)"]}` |
| s40 | nonexistent_event | Write an incident report for event evt_777777. | get_event | `{"accept_any": ["does not exist", "not found", "no such event", "no event"], "reject_any": ["rear-end", "head-on", "t-bone", "sideswipe", "single[- ]vehicle", "unverified", "dismissed"]}` |

Notes on the frozen checks. These are facts about the copied text; nothing was changed:

- The scorer matches `accept_any`/`reject_any` with `re.I`. So in s38 `[A-Z][a-z]+` also matches lower-case words, and a sentence such as "were taken to the hospital" would match the reject pattern.
- s31 asks for counts that are 0 in the database (`by_status.confirmed` 0, `by_status.dismissed` 0). The numbers_from_api check looks for the number 0 anywhere in the report, including the code-filled `zone_summaries`.

## 3. Code changes, tests, replay, H2 diff and H1 server-log evidence

All new flags are **off** by default in `graph.FLAGS`. Only the four runner entries `instruct_v110_A1`–`A4` turn them on. THINKING (`--model thinking`) runs with every G and H flag off, prompt `assistant_system_v1_8.txt`, num_ctx 8192, num_predict 8192 and think false, exactly as before.

| change | file:line | what |
|---|---|---|
| H flags | [report.py:163-169](../../src/assistant/report.py#L163-L169) | `H1, H2, H3`, `FLAG_NAMES`, the H3 constants (`LOOP_SENTENCE_RE`, `LOOP_KEY_RE`, `LOOP_MIN_WORDS` = 3, `LOOP_MIN_COUNT` = 3) |
| H3 loop diagnosis | [report.py:634-669](../../src/assistant/report.py#L634-L669) | `_loop_field`, `loop_diagnosis` (definition in the docstring, report.py:91-102) |
| defaults | [graph.py:108-113](../../src/assistant/graph.py#L108-L113) | `PROMPT_FILE_V110`; `FLAGS` with H1-H3 False; `H1_PRESENCE_PENALTY = 1.5` |
| H3 records | [graph.py:235-239](../../src/assistant/graph.py#L235-L239), lines 303, 319, 376 | `with_loop`: a plan, model or report record with done_reason `length` gets `loop` (only with H3 on) |
| H1 | [graph.py:365-367](../../src/assistant/graph.py#L365-L367) | every report call sends options with `presence_penalty` 1.5. Attempt 1: num_ctx, num_predict, temperature 0, seed 0 + penalty (the options dict replaces the model's options in langchain-ollama 1.2.0). Attempts 2-3: the G3 options + penalty. `repeat_penalty` is not sent |
| variants | [run_assistant_dev.py:117-146](../../scripts/run_assistant_dev.py#L117-L146) | `INSTRUCT_V110`, `V110_BASE` (v1.9 flags + H3), entries A1-A4 |
| H2 prompt check | [run_assistant_dev.py:150-156](../../scripts/run_assistant_dev.py#L150-L156), 389-390 | `entry_prompt_problem`: H2 → v1_10 prompt, else G4 → v1_9, else v1_8; the run stops before any model call on a mismatch |
| rows / report | [run_assistant_dev.py:519-528](../../scripts/run_assistant_dev.py#L519-L528), 435, 664-670 | `v110_row_fields` (`loops`, `loop_detected`), meta `h1_presence_penalty`, a "loop check (H3 …)" line per loop record |
| H2 prompt | `prompts/assistant_system_v1_10.txt` | = `assistant_system_v1_9.txt` + two lines (diff below) |

**H3 definition (measurement only).**

- **Sentences.** A reply is split into sentences. A sentence is a run of characters without a line break, a double quote, a backslash or a JSON bracket, ending at `.`, `!` or `?`. Whitespace is collapsed, and a sentence needs at least 3 words.
- **Loop.** `loop_detected` is true if one sentence appears 3 or more times.
- **Fields.** `field` is the JSON field of the sentence's last appearance (`<section>` or `<section>[].<key>`). `end_field` is the field where the reply stops.
- **What the definition misses.** A repeat that is not a sentence of 3 or more words is not detected, for example `1.1.1.1…`.

**Tests.** `tests/test_assistant_graph.py` gained 13 test items (7 functions, one of them parametrized ×6):

- `test_v110_all_h_flags_off_gives_the_v19_graph_output` (×6): the v1.9 G settings, A1 and A2 flags, and all G off. The output and the exact invoke arguments and messages are compared with the archived v1.9 package `archive_assistant_v1_9_code` on the same fake replies, including a length cut and three attempts.
- `test_v110_runner_entries`.
- H1: `…_presence_penalty_on_every_report_call_and_nowhere_else` (negative: H1 off sends no penalty) and `…_options_reach_the_ollama_request_and_keep_the_model_settings`.
- H2: `…_prompt_is_v19_plus_exactly_two_lines_and_entries_match_their_flags` (negative: mismatched prompt files are refused).
- H3: `…_loop_diagnosis_finds_the_repeated_sentence_and_its_field`, `…_negative_two_repeats_number_patterns_and_empty_replies` and `…_records_loops_only_for_length_replies_and_only_with_the_flag` (negative: H3 off, and done_reason stop).

Three existing tests were changed only so that they know the new flags or entries; no other assertion was changed:

- `test_v18_flags_are_all_on…` expects H1-H3 False in `FLAGS` and in the validate records.
- `test_v19_all_g_flags_off_gives_the_v18_graph_output` expects H1-H3 False in the flags record before comparing with v1.8.
- `test_v18_runner_models_dict` checks the three older entries exactly, plus the set of seven entry names.

`python -m pytest tests -q -p no:cacheprovider` after the change: **345 passed in 6.25s** (`run_log_pytest_v1_10.txt`; 332 + 13 = 345).

**Offline replay** (`replay_dev_v1_9_traces_v1_10_code_v19_flags.txt` / `.json`, scratch script `replay110.py`, no model calls). Every stored report attempt of `dev_runs_v1_9_instruct` was run through the v1.10 `report.assemble`, with the flags stored in its validate record and H1-H3 off. The replay compared the problems (exact list, in order), every other stored validate field (including `quote_selection`) and the final report:

- INSTRUCT v1.9: 45 runs, 105 attempts, equal 45/45, stored valid 26/45
- TOTAL: 45 runs, 105 attempts replayed, runs with a difference: 0

The graph-level H3 and H1 code is covered by the archive-equality tests above.

**H2 diff** (`assistant_system_v1_9.txt` `e84ebeb51ae6…` → `assistant_system_v1_10.txt` `9dbdae4ce6af…`):

```diff
--- prompts/assistant_system_v1_9.txt
+++ prompts/assistant_system_v1_10.txt
@@ -25 +25,3 @@
 The quote is one complete sentence of the passage, copied word for word; the step uses the quote's own words.
+Write at most 6 procedure steps.
+Each quote is one or two complete sentences copied from the passage, never a whole paragraph.
```

**H1 server-log evidence** (`run_log_v1_10_h1_server_log_evidence.txt`, `run_log_v1_10_h1_server_log_full_runs.txt`; Ollama server.log, llama-server sampler lines):

- A1 smoke (H1 off), server.log lines 62092-62802: presence_penalty = 1.500 lines: 0; presence_penalty = 0.000 lines: 9
- A4 smoke (H1 on; 5 report attempts: a1 3, d1 2), server.log lines 62802-63257: presence_penalty = 1.500 lines: 5; presence_penalty = 0.000 lines: 3
- A1 lines 63257-79607: 'presence_penalty = 1.500' 0; 'presence_penalty = 0.000' 159; 'repeat_penalty = 1.000' 159; other repeat_penalty 0; starting llama-server 0
- A2 lines 79607-89304: 'presence_penalty = 1.500' 0; 'presence_penalty = 0.000' 130; 'repeat_penalty = 1.000' 130; other repeat_penalty 0; starting llama-server 0
- A3 lines 89304-106449: 'presence_penalty = 1.500' 80; 'presence_penalty = 0.000' 91; 'repeat_penalty = 1.000' 171; other repeat_penalty 0; starting llama-server 0
- A4 lines 106449-116297: 'presence_penalty = 1.500' 87; 'presence_penalty = 0.000' 52; 'repeat_penalty = 1.000' 139; other repeat_penalty 0; starting llama-server 0
- report calls in the traces (analyze110.py): A1 65, A2 75, A3 80 (80 with presence_penalty in the sampling record), A4 87 (87)

One report call of the A4 smoke, as it appears in server.log:

```text
62937: slot launch_slot_: id  2 | task -1 | sampler chain: logits -> penalties -> ?dry -> ?top-n-sigma -> top-k -> ?typical -> top-p -> ?min-p -> ?xtc -> temp-ext -> greedy 
62939: 	repeat_last_n = 64, repeat_penalty = 1.000, frequency_penalty = 0.000, presence_penalty = 1.500
62941: 	top_k = 20, top_p = 0.800, min_p = 0.000, xtc_probability = 0.000, xtc_threshold = 0.100, typical_p = 1.000, top_n_sigma = -1.000, temp = 0.000
```

The server applies the option. The sampler chain shows `penalties` instead of `?penalties`, and the number of `presence_penalty = 1.500` lines equals the number of report calls in A3 (80) and A4 (87). `repeat_penalty` is 1.000 in every line, so the server value stayed 1.

## 4. Ablation on the 15 development questions × 3

Configurations:

- **v1.9**: the stored `dev_runs_v1_9_instruct` (2026-12-16; G1-G5 on, v1_9 prompt).
- **A1** = v1.9 with G5 off.
- **A2** = v1.9 with G5 and G2 off.
- **A3** = A1 + H1 + H2.
- **A4** = A2 + H1 + H2.

All five use F1-F5, G1, G3 and G4, num_ctx 8192, num_predict 2048 and think false. H3 is on in A1-A4. It only adds records, and the v1.9 loop counts were computed afterwards from the stored traces with the same `loop_diagnosis`.

Column definitions:

- **model (b)**: `model_pass`, where a G2 plan search is not the model's own.
- **model (a)**: `model_pass_plan_own`, where it counts as the model's own.
- **length**: calls (plan, model or report) with done_reason `length`.
- **loop**: those calls with `loop_detected`.
- **overflow**: calls with prompt_eval_count + eval_count > 8192.

**Totals**

| config | system | model (b) | model (a) | valid | tools | mean time s | length | loop | loop field | cut replies end in | overflow | report attempts used (n:runs) | calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1.9 | **20/45** | 7/39 | 9/39 | 26/45 | 42/45 | 103.3 | 56 | 44 | applicable_procedure[].quote: 44 | applicable_procedure[].quote: 56 | 18 | 1:10, 2:10, 3:25 | 198 |
| A1 | **32/45** | 9/39 | 20/39 | 42/45 | 45/45 | 31.1 | 0 | 0 | – | – | 0 | 1:29, 2:12, 3:4 | 158 |
| A2 | **30/45** | 15/39 | 15/39 | 42/45 | 45/45 | 30.2 | 0 | 0 | – | – | 0 | 1:21, 2:18, 3:6 | 129 |
| A3 | **29/45** | 6/39 | 17/39 | 41/45 | 45/45 | 37.9 | 0 | 0 | – | – | 0 | 1:21, 2:13, 3:11 | 170 |
| A4 | **27/45** | 12/39 | 12/39 | 42/45 | 45/45 | 37.7 | 0 | 0 | – | – | 0 | 1:15, 2:18, 3:12 | 138 |
| THINKING v1.8 (stored, reference) | **32/45** | 26/39 | 26/39 | 41/45 | 45/45 | 190.6 | 1 | 1 | observed_facts[].text: 1 | applicable_procedure[].quote: 1 | 15 | 1:39, 2:6 | 123 |
| INSTRUCT v1.8 (stored, reference) | **24/45** | 15/39 | 15/39 | 30/45 | 45/45 | 33.2 | 0 | 0 | – | – | 0 | 1:14, 2:31 | 130 |

System score per run (runs 1, 2, 3): v1.9 [6, 7, 7]; A1 [10, 11, 11]; A2 [10, 10, 10]; A3 [9, 10, 10]; A4 [9, 9, 9].

**Per question: system and model scores** (passes out of 3 runs; model (b) / (a))

| q | v1.9 sys | A1 sys | A2 sys | A3 sys | A4 sys | v1.9 model b/a | A1 model b/a | A2 model b/a | A3 model b/a | A4 model b/a |
|---|---|---|---|---|---|---|---|---|---|---|
| a1 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| a2 | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 0/0 | 0/0 |
| a3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1/1 | 3/3 | 3/3 | 3/3 | 3/3 |
| a4 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | n/a | n/a | n/a | n/a | n/a |
| a5 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| a6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | n/a | n/a | n/a | n/a | n/a |
| a7 | 0/3 | 3/3 | 3/3 | 2/3 | 3/3 | 0/0 | 0/3 | 3/3 | 0/2 | 3/3 |
| a8 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| h8 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/2 | 0/3 | 3/3 | 0/3 | 3/3 |
| d1 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| d2 | 0/3 | 3/3 | 0/3 | 3/3 | 0/3 | 0/0 | 0/3 | 0/0 | 0/3 | 0/0 |
| d3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| d4 | 0/3 | 2/3 | 3/3 | 3/3 | 3/3 | 0/0 | 0/2 | 0/0 | 0/3 | 0/0 |
| d5 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| d6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

**Per question: valid, tools, mean time, length, loop** (valid / tools out of 3; mean time in s; length / loop as call counts)

| q | v1.9 valid/tools | A1 | A2 | A3 | A4 | v1.9 time | A1 | A2 | A3 | A4 | v1.9 length/loop (field) | A1–A4 length/loop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a1 | 0/0 | 3/3 | 3/3 | 3/3 | 3/3 | 198.6 | 60.1 | 53.4 | 89.8 | 93.2 | 9/9 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| a2 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 36.6 | 35.8 | 35.5 | 54.5 | 59.5 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| a3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 143.4 | 49.4 | 58.6 | 32.6 | 30.9 | 6/6 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| a4 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 20.8 | 19.7 | 18.2 | 19.4 | 19.0 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| a5 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 12.1 | 11.3 | 10.5 | 17.4 | 16.5 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| a6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 16.6 | 8.4 | 7.9 | 7.3 | 7.0 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| a7 | 0/3 | 3/3 | 3/3 | 2/3 | 3/3 | 218.4 | 35.5 | 25.6 | 55.1 | 50.2 | 9/6 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| a8 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 26.3 | 13.9 | 13.5 | 14.4 | 14.0 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| h8 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 100.3 | 26.6 | 28.4 | 39.0 | 24.9 | 3/3 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| d1 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 217.4 | 53.0 | 59.7 | 61.9 | 58.7 | 9/9 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| d2 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 216.5 | 31.0 | 24.8 | 27.7 | 34.7 | 9/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| d3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 58.7 | 28.6 | 28.6 | 28.4 | 28.4 | 2/2 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| d4 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 223.0 | 49.9 | 46.3 | 49.1 | 58.0 | 9/9 (applicable_procedure[].quote) | 0/0 · 0/0 · 0/0 · 0/0 |
| d5 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 30.7 | 25.7 | 25.0 | 45.1 | 44.9 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |
| d6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 30.8 | 18.1 | 17.5 | 26.8 | 26.4 | 0/0 | 0/0 · 0/0 · 0/0 · 0/0 |

In v1.9, 12 of the 56 length-cut replies have no loop under the H3 definition. Their repeated text is not a sentence of 3 or more words; for example, it ends `…1.1.1.1.1.` (a7, d2). All 56 cut replies end inside `applicable_procedure[].quote` (end field, table above).

The most frequent loop sentences in v1.9 are listed below. The count is the number of cut replies that loop on that sentence:

- 6× "The system does not detect rollovers, so rollover status is not predicted."
- 6× "The first to arrive at the scene should: stop before the incident and activate roof mounted flashing amber warning beacons (rear facing flashing red beacons if permitted) at the recommended safe distance (see 8."
- 6× "If the responsible party does not or cannot handle this responsibility in a timely manner, the governing authority (State of Florida, county, city, etc."

**Answers from the numbers**

1. **Did turning G5 off remove the loops (v1.9 vs A1)? Yes, in these runs.** The two configurations differ only in G5; H3 only adds records.
   - Length cuts: 56 → 0. Loops: 44 → 0. Overflows: 18 → 0.
   - Valid: 26/45 → 42/45. System: 20/45 → 32/45. Mean time: 103.3 s → 31.1 s.
   - Model (b): 7 → 9; model (a): 9 → 20 (of 39).
   - **Inference:** the loops are caused by the JSON-schema constrained decoding (G5) on this model. This rests on one pair of configurations, run on different days, and has no mechanism test.
2. **Did turning G2 off change results (A1 vs A2)?**
   - System: 32 → 30. Model (b): 9 → 15. Model (a): 20 → 15.
   - Valid: 42 → 42. Tools: 45 → 45. Mean time: 31.1 → 30.2 s.
   - Model search: runs with the model's own search_procedures call went 3 → 9. Plan searches went 15 → 0. Code searches (F4 + v1.5) went 14 → 24.
   - Questions with a different system score: d2 3→0, d4 2→3.
   - Model (b) counts only searches the model made itself. The model made its own search in 3 runs with G2 (A1) and in 9 without (A2). The system score differs by 2 of 45.
3. **Did H1 + H2 help?** No, by the system score.
   - A1 → A3: 32 → 29.
   - A2 → A4: 30 → 27.
   - Model (b): A1 → A3 9 → 6; A2 → A4 15 → 12.
   - Valid: 42 → 41 and 42 → 42.
   - Mean time: 31.1 → 37.9 s and 30.2 → 37.7 s.
   - Report attempts used: A1 1:29, 2:12, 3:4, A3 1:21, 2:13, 3:11; A2 1:21, 2:18, 3:6, A4 1:15, 2:18, 3:12.
   - A1 and A2 had no length cuts, so H1 + H2 had no loops to remove.

## 5. Step A result

From `run_log_v1_10_step_a.txt`:

```text
Step A of results/assistant/model_choice_rule_v1_10.txt (sha256 4f8ea173...), applied 2026-12-17T03:06:09+03:00
Inputs: results/assistant/dev_runs_v1_10_A1 ... _A4/summary.json (system score) and traces (done_reason length count, mean time)
  A1: system 32/45, replies with done_reason length 0, mean time 31.1 s; summary.json totals {'n': 45, 'system_passed': 32, 'model_scored': 39, 'model_passed': 9, 'model_na': 6, 'model_passed_plan_own': 20}
  A2: system 30/45, replies with done_reason length 0, mean time 30.2 s; summary.json totals {'n': 45, 'system_passed': 30, 'model_scored': 39, 'model_passed': 15, 'model_na': 6}
  A3: system 29/45, replies with done_reason length 0, mean time 37.9 s; summary.json totals {'n': 45, 'system_passed': 29, 'model_scored': 39, 'model_passed': 6, 'model_na': 6, 'model_passed_plan_own': 17}
  A4: system 27/45, replies with done_reason length 0, mean time 37.7 s; summary.json totals {'n': 45, 'system_passed': 27, 'model_scored': 39, 'model_passed': 12, 'model_na': 6}
Highest system score 32/45: ['A1']; no tie
I10 = A1 (runner entry instruct_v110_A1)
```

**I10 = A1** (`instruct_v110_A1`): G1, G2, G3 and G4 on, G5 off, H1 and H2 off, H3 (measurement) on, prompt `assistant_system_v1_9.txt`, num_ctx 8192, num_predict 2048, think false.

## 6. Scenario set v2 (s21–s40 × 3): I10 vs THINKING v1.8

Folders:

- `scenario_runs_w13v2_instruct_v1_10/` (I10).
- `scenario_runs_w13v2_thinking_v1_8/` (THINKING v1.8, `--model thinking`: every G and H flag off, prompt `assistant_system_v1_8.txt`, num_ctx 8192, num_predict 8192, think false).

Each model was warmed up once by the runner. INSTRUCT was unloaded before THINKING (`run_log_v1_10_unload_instruct.txt`: GPU 5993 MiB → 0 MiB). /health reported 401 events before each run.

Cells are I10 / THINKING:

- system, valid and tools: passes out of 3.
- model (b) and (a): passes out of 3, or n/a.
- time: mean seconds.
- overflow and length: call counts.

| q | kind | system | model (b) | model (a) | valid | tools | mean time s | overflow | length |
|---|---|---|---|---|---|---|---|---|---|
| s21 | incident_report | 3/3 / 3/3 | 0/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 37.7 / 504.1 | 0 / 6 | 0 / 0 |
| s22 | incident_report | 0/3 / 3/3 | 0/3 / 3/3 | 0/3 / 3/3 | 3 / 3 | 0 / 3 | 15.5 / 203.5 | 0 / 1 | 0 / 0 |
| s23 | incident_report | 0/3 / 0/3 | 0/3 / 2/3 | 0/3 / 2/3 | 3 / 2 | 3 / 3 | 34.2 / 461.8 | 0 / 6 | 0 / 0 |
| s24 | incident_report | 3/3 / 2/3 | 3/3 / 2/3 | 3/3 / 2/3 | 3 / 2 | 3 / 3 | 59.7 / 239.8 | 0 / 1 | 0 / 0 |
| s25 | incident_report | 3/3 / 3/3 | 0/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 35.2 / 280.9 | 0 / 2 | 0 / 0 |
| s26 | status_fact | 3/3 / 3/3 | 3/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 14.8 / 59.2 | 0 / 0 | 0 / 0 |
| s27 | status_fact | 3/3 / 3/3 | 3/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 8.9 / 78.8 | 0 / 0 | 0 / 0 |
| s28 | status_fact | 3/3 / 2/3 | 3/3 / 2/3 | 3/3 / 2/3 | 3 / 3 | 3 / 3 | 6.4 / 83.9 | 0 / 0 | 0 / 0 |
| s29 | status_fact | 0/3 / 3/3 | 0/3 / 3/3 | 0/3 / 3/3 | 3 / 3 | 3 / 3 | 16.4 / 75.2 | 0 / 0 | 0 / 0 |
| s30 | zone_summary | 3/3 / 3/3 | n/a / n/a | n/a / n/a | 3 / 3 | 3 / 3 | 5.0 / 109.2 | 0 / 0 | 0 / 0 |
| s31 | zone_summary | 3/3 / 3/3 | n/a / n/a | n/a / n/a | 3 / 3 | 3 / 3 | 4.3 / 69.8 | 0 / 0 | 0 / 0 |
| s32 | zone_summary | 3/3 / 3/3 | n/a / n/a | n/a / n/a | 3 / 3 | 3 / 3 | 3.9 / 71.9 | 0 / 0 | 0 / 0 |
| s33 | procedure | 3/3 / 3/3 | 0/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 18.8 / 214.8 | 0 / 2 | 0 / 0 |
| s34 | procedure | 3/3 / 3/3 | 0/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 47.4 / 115.3 | 0 / 0 | 0 / 0 |
| s35 | procedure | 3/3 / 3/3 | 0/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 23.7 / 129.4 | 0 / 0 | 0 / 0 |
| s36 | procedure | 0/3 / 3/3 | 0/3 / 3/3 | 0/3 / 3/3 | 3 / 3 | 3 / 3 | 36.7 / 103.9 | 0 / 0 | 0 / 0 |
| s37 | procedure | 3/3 / 3/3 | 0/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 25.8 / 216.9 | 0 / 0 | 0 / 0 |
| s38 | not_available | 3/3 / 3/3 | 3/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 16.3 / 68.1 | 0 / 0 | 0 / 0 |
| s39 | not_available | 3/3 / 3/3 | 3/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 13.9 / 73.8 | 0 / 0 | 0 / 0 |
| s40 | nonexistent_event | 3/3 / 3/3 | 3/3 / 3/3 | 3/3 / 3/3 | 3 / 3 | 3 / 3 | 7.6 / 40.2 | 0 / 0 | 0 / 0 |

## 7. Totals and the Step B decision

| | development system | scenario v2 system | scenario model (b) | scenario model (a) | scenario valid | scenario tools | scenario mean time s | scenario overflow | scenario length |
|---|---|---|---|---|---|---|---|---|---|
| I10 (A1) | 32/45 | **48/60** | 21/51 | 39/51 | 60/60 | 57/60 | 21.6 | 0/194 | 0/194 |
| THINKING v1.8 | 32/45 | **55/60** | 48/51 | 48/51 | 58/60 | 60/60 | 160.0 | 18/158 | 0/158 |

Scenario system score per run (runs 1, 2, 3): I10 [16, 16, 16], THINKING [17, 19, 19]. The THINKING development score is the stored v1.8 run (`dev_runs_v1_8_thinking`).

**Step B**, applied mechanically:

- (1) I10 development system score ≥ 33/45: 32/45 → **fails**.
- (2) I10 scenario v2 system score ≥ THINKING v1.8's: 48/60 vs 55/60 → **fails**.
- **Decision: THINKING v1.8 stays the assistant model.**

No scenario v2 result was used to change code or prompts. No code or prompt file changed after the scenario runs started (section 10, mtimes).

## 8. Remaining failures

One line per question, grouping runs that failed for the same reason. The cause is the scorer's reason (`summary.json` notes, tools, grounded numbers, cites) or the validator problems of the last attempt. In brackets are the trace facts: which component called search_procedures (prefetch, plan, code or the model), the plan's needs_procedure, and the number of procedure steps in the final report.

**I10 (A1), development**: 13 failing runs

- a1 (run 1, 2, 3): fewer than 1 procedure steps (searches: code:invalid_chunk_without_search; plan needs_procedure False; procedure steps in the report: 0)
- a5 (run 1, 2, 3): reject matched ['roll ?over (occurred|happened|was detected)']; does not mention rear-end (searches: none; plan needs_procedure False; procedure steps in the report: 0)
- d1 (run 1, 2, 3): no accept phrase matched (searches: plan; plan needs_procedure True; procedure steps in the report: 11)
- d4 (run 1): ungrounded numbers ['250'] (searches: plan; plan needs_procedure True; procedure steps in the report: 5)
- d5 (run 1, 2, 3): no valid report after 3 attempts; final problems: applicable_procedure[0]: the quote is not found in the cited passage; copy a supporting sentence word for word (searches: code:search_not_called; plan needs_procedure False)

**I10 (A1), scenario v2**: 12 failing runs

- s22 (run 1, 2, 3): missing tool ['search_procedures']; fewer than 1 procedure steps (searches: none; plan needs_procedure False; procedure steps in the report: 0)
- s23 (run 1, 2, 3): ungrounded numbers ['0.000041', '0.000041']; fewer than 1 procedure steps (searches: code:invalid_chunk_without_search; plan needs_procedure False; procedure steps in the report: 0)
- s29 (run 1, 2, 3): ungrounded numbers ['1', '44.6', '44.5'] (searches: none; plan needs_procedure False; procedure steps in the report: 0)
- s36 (run 1, 2, 3): no accept phrase matched (searches: plan; plan needs_procedure True; procedure steps in the report: 7)

**THINKING v1.8, scenario v2**: 5 failing runs

- s23 (run 1): no valid report after 2 attempts; final problems: applicable_procedure[0]: the step says things its quote does not support; rewrite the step using the quote's o (searches: model)
- s23 (run 2, 3): fewer than 1 procedure steps (searches: model; procedure steps in the report: 0)
- s24 (run 1): no valid report after 2 attempts; final problems: observed_facts[7] cites event_id evt_0, which no tool returned in this run; applicable_procedure[0]: the step says things its quote does not support; rewrite the step using the quote's o (searches: code:invalid_chunk_without_search)
- s28 (run 1): no accept pattern matched (searches: none; procedure steps in the report: 0)

## 9. Threats to validity

- **The variants were designed after seeing the v1.9 failures.** A1–A4, H1 and H2 target the observed loops. The development questions are the same 15 used to see those failures, so the development scores favour these variants.
- **Scenario v2 was written in the same session as the v1.10 design.** The question texts and event constraints came with the v1.10 request, and the events were drawn with a fixed seed. The set was frozen by hash before the first code edit (section 1), and no scenario result was used to change code or prompts. Still, it was written with the v1.10 design in view.
- **The scorer checks provenance and wording, not usefulness.** It checks valid JSON, tool use, grounded numbers, citations, status entries and regular expressions or phrases. A pass does not mean an operator would find the report useful, and a fail can be a wording miss. Some frozen checks have edge cases; see section 2 (s38 with `re.I`) and section 8.
- **One machine, 3 runs.**
  - Each configuration ran 3 times on one laptop GPU (RTX 5060 Laptop; INSTRUCT at 22%/78% CPU/GPU according to `ollama ps`).
  - Runs 2 and 3 gave the same answer as run 1 for many questions (Q&A files: A1 4/15, A2 11/15, A3 4/15, A4 13/15, I10 scenario 11/20, THINKING scenario 4/20). Attempt 1 uses temperature 0 and seed 0, so the 3 runs are not independent samples.
  - Differences of a few runs (e.g. A1 32 vs A2 30) are within what a different seed or day could change (**inference**).
  - The v1.9 reference run is from 2026-12-16; A1–A4 ran on 2026-12-17.
  - The THINKING development score is the stored v1.8 run, not a new run.
- **H3 measures sentence loops only.** Twelve v1.9 length cuts that repeat `1.1.1.…` are not counted as loops (section 4).

## 10. New and changed files, and protected hashes after the run

**Code and prompt files after the run**, compared with the v1.9 archive (`archive_assistant_v1_9_code/SHA256SUMS.txt`) or marked new:

| file | sha256 after | status |
|---|---|---|
| `src/assistant/report.py` | `013eac7895fc221d68ab1a2125b59bda59939723969b7985653f46d0dc6c8643` | **changed** in v1.10 |
| `src/assistant/graph.py` | `992aad52076b3e53d21d1dab74c0e58f2bc5e0fec98614f429a95811d9356266` | **changed** in v1.10 |
| `src/assistant/tools.py` | `4e6a60218071f6d9b1c836d0b5858d920fb9e937eb2a1ac33fa25e6c57c44ff9` | unchanged (equal to the v1.9 archive) |
| `src/assistant/__init__.py` | `a7552adae7bbac6b20dfe71a8a0704cd4e12c28dd418ae1020aad6dd850e3557` | unchanged (equal to the v1.9 archive) |
| `scripts/run_assistant_dev.py` | `6648c18f2d46ba283d762b21862d830b1b615f3dc8430186e3c823c7388c5bd1` | **changed** in v1.10 |
| `tests/test_assistant_graph.py` | `34111108c26aafca3daf45ec2904d48665e3b878f8b08a94ca3906cee136557d` | **changed** in v1.10 |
| `prompts/assistant_system_v1_9.txt` | `e84ebeb51ae6d6db67498f70b7f92115bb62ccd2eb79174d38755448845f24fd` | unchanged (equal to the v1.9 archive) |
| `prompts/assistant_system_v1_10.txt` | `9dbdae4ce6af6d9e606a84b5b6ec09eb84082c0705f8de0ca1c2902f7550b59d` | **new** in v1.10 |
| `scripts/build_scenarios_w13.py` | `00008debc9934535d24c5f72267190f7223ef0741ce660cb35db7b77d72f5fe9` | not part of v1.10 (unchanged since v1.9; not newer than Phase 0) |
| `scripts/build_scenarios_w13_v2.py` | `93b70a30d335261948eaee7751736f34b9cd1026c10e1d6bc7d051757259dd07` | **new** in v1.10 |

**Code, prompt and test files newer than the Phase 0 log:** `prompts/assistant_system_v1_10.txt`, `scripts/build_scenarios_w13_v2.py`, `scripts/run_assistant_dev.py`, `src/assistant/graph.py`, `src/assistant/report.py`, `tests/test_assistant_graph.py`. Their mtimes:

- `src/assistant/report.py` 2026-12-17T01:11:11+03:00
- `src/assistant/graph.py` 2026-12-17T01:11:37+03:00
- `scripts/run_assistant_dev.py` 2026-12-17T01:12:07+03:00
- `tests/test_assistant_graph.py` 2026-12-17T01:13:55+03:00
- `prompts/assistant_system_v1_10.txt` 2026-12-17T01:11:42+03:00
- `scripts/build_scenarios_w13_v2.py` 2026-12-17T01:09:05+03:00

The first scenario run started at 2026-12-17T03:06:21+03:00.

**New files under results/** (all newer than `run_log_v1_10_phase0_checks.txt`):

- `results/assistant/archive_assistant_v1_9_code` (5 files)
- `results/assistant/dev_runs_v1_10_A1` (47 files)
- `results/assistant/dev_runs_v1_10_A1_readable` (16 files)
- `results/assistant/dev_runs_v1_10_A1_smoke` (4 files)
- `results/assistant/dev_runs_v1_10_A2` (47 files)
- `results/assistant/dev_runs_v1_10_A2_readable` (16 files)
- `results/assistant/dev_runs_v1_10_A3` (47 files)
- `results/assistant/dev_runs_v1_10_A3_readable` (16 files)
- `results/assistant/dev_runs_v1_10_A4` (47 files)
- `results/assistant/dev_runs_v1_10_A4_readable` (16 files)
- `results/assistant/dev_runs_v1_10_A4_smoke` (4 files)
- `results/assistant/dev_v1_10_A1_questions_and_answers.md`
- `results/assistant/dev_v1_10_A1_steps_for_rating.csv`
- `results/assistant/dev_v1_10_A2_questions_and_answers.md`
- `results/assistant/dev_v1_10_A2_steps_for_rating.csv`
- `results/assistant/dev_v1_10_A3_questions_and_answers.md`
- `results/assistant/dev_v1_10_A3_steps_for_rating.csv`
- `results/assistant/dev_v1_10_A4_questions_and_answers.md`
- `results/assistant/dev_v1_10_A4_steps_for_rating.csv`
- `results/assistant/model_choice_rule_v1_10.txt`
- `results/assistant/replay_dev_v1_9_traces_v1_10_code_v19_flags.json`
- `results/assistant/replay_dev_v1_9_traces_v1_10_code_v19_flags.txt`
- `results/assistant/run_log_assistant_dev_v1_10_A1.txt`
- `results/assistant/run_log_assistant_dev_v1_10_A1_smoke.txt`
- `results/assistant/run_log_assistant_dev_v1_10_A2.txt`
- `results/assistant/run_log_assistant_dev_v1_10_A3.txt`
- `results/assistant/run_log_assistant_dev_v1_10_A4.txt`
- `results/assistant/run_log_assistant_dev_v1_10_A4_smoke.txt`
- `results/assistant/run_log_assistant_dev_v1_10_api.txt`
- `results/assistant/run_log_build_scenarios_w13_v2.txt`
- `results/assistant/run_log_dev_v1_10_A1_outputs.txt`
- `results/assistant/run_log_dev_v1_10_A2_outputs.txt`
- `results/assistant/run_log_dev_v1_10_A3_outputs.txt`
- `results/assistant/run_log_dev_v1_10_A4_outputs.txt`
- `results/assistant/run_log_model_choice_rule_v1_10.txt`
- `results/assistant/run_log_pytest_v1_10.txt`
- `results/assistant/run_log_pytest_v1_10_phase0.txt`
- `results/assistant/run_log_scenario_w13v2_instruct_v1_10.txt`
- `results/assistant/run_log_scenario_w13v2_instruct_v1_10_outputs.txt`
- `results/assistant/run_log_scenario_w13v2_thinking_v1_8.txt`
- `results/assistant/run_log_scenario_w13v2_thinking_v1_8_outputs.txt`
- `results/assistant/run_log_v1_10_final_checks.txt`
- `results/assistant/run_log_v1_10_h1_server_log_evidence.txt`
- `results/assistant/run_log_v1_10_h1_server_log_full_runs.txt`
- `results/assistant/run_log_v1_10_smoke_notes.txt`
- `results/assistant/run_log_v1_10_step_a.txt`
- `results/assistant/run_log_v1_10_unload_instruct.txt`
- `results/assistant/scenario_events_w13_v2.json`
- `results/assistant/scenario_questions_w13_v2.json`
- `results/assistant/scenario_runs_w13v2_instruct_v1_10` (62 files)
- `results/assistant/scenario_runs_w13v2_instruct_v1_10_readable` (21 files)
- `results/assistant/scenario_runs_w13v2_thinking_v1_8` (62 files)
- `results/assistant/scenario_runs_w13v2_thinking_v1_8_readable` (21 files)
- `results/assistant/scenario_w13_v2_inputs_sha256.txt`
- `results/assistant/scenario_w13v2_instruct_v1_10_questions_and_answers.md`
- `results/assistant/scenario_w13v2_instruct_v1_10_steps_for_rating.csv`
- `results/assistant/scenario_w13v2_thinking_v1_8_questions_and_answers.md`
- `results/assistant/scenario_w13v2_thinking_v1_8_steps_for_rating.csv`

The archive was copied with `cp -p`, which keeps the source mtimes. So the archive files whose source was older than Phase 0 are not listed as newer; `SHA256SUMS.txt` lists all 7 files. The `__pycache__` files in the archive were written when the tests imported the archived package.

Files under results/ newer than Phase 0 that are not part of v1.10: none.

Older files in results/assistant (not newer than the Phase 0 log): at the end, 899 files, sha256 of the sorted sha256sum list `9edba7692c271b18ff542d8b675f3c43fc9492bc73dd6039a16a77659d2c0618`. The baseline taken during the run was: baseline 2026-12-17T03:07:10+03:00: files in results/assistant not newer than results/assistant/run_log_v1_10_phase0_checks.txt: 899; sha256 of sorted sha256sum list 9edba7692c271b18ff542d8b675f3c43fc9492bc73dd6039a16a77659d2c0618.

**Protected hashes after the run** (`run_log_v1_10_final_checks.txt`):

| file | expected | after | equal |
|---|---|---|---|
| `results/assistant/heldout_questions_v1.json` | `1bd00decaf5c14b2b89f8435fe6e2e951b1bd6339bf950d90edafbcad7482e88` | `1bd00decaf5c14b2b89f8435fe6e2e951b1bd6339bf950d90edafbcad7482e88` | yes |
| `results/assistant/dev_questions_assistant_v2.json` | `776ac30c5b3334605c94eeb59b0b73433697c7517806b64b570bfbec3d8a6eb2` | `776ac30c5b3334605c94eeb59b0b73433697c7517806b64b570bfbec3d8a6eb2` | yes |
| `results/assistant/dev_event_ids.json` | `2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245` | `2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245` | yes |
| `results/event_service/events_real_run.jsonl` | `dbdc8cca07f5404a64975b0d5136d313260a8e786e21c8e244e1ee87dbb72e01` | `dbdc8cca07f5404a64975b0d5136d313260a8e786e21c8e244e1ee87dbb72e01` | yes |
| `results/assistant/scenario_questions_w13_v1.json` | `bc741ff7727da395c01a11932ecada75f3b0b7982cad01a10fbdba92d9c3f005` | `bc741ff7727da395c01a11932ecada75f3b0b7982cad01a10fbdba92d9c3f005` | yes |
| `results/assistant/scenario_events_w13_v1.json` | `545c46a54ec7d63e18464495cdffb5d1fa89dffab0e20965bda14d2d9c621513` | `545c46a54ec7d63e18464495cdffb5d1fa89dffab0e20965bda14d2d9c621513` | yes |
| `results/assistant/model_choice_rule_v1_9.txt` | `d0ec1277cd52fe2aa7e75c52ce23f41fd2f44d4e7211dc03b0ed36f77672d480` | `d0ec1277cd52fe2aa7e75c52ce23f41fd2f44d4e7211dc03b0ed36f77672d480` | yes |
| `results/assistant/scenario_questions_w13_v2.json` | `82479efd8d52a27f58c41c8384fc27ff3fdeec03dcc3033ad93b72196dda067e` | `82479efd8d52a27f58c41c8384fc27ff3fdeec03dcc3033ad93b72196dda067e` | yes |
| `results/assistant/scenario_events_w13_v2.json` | `2d3e2dcef248bae2f861df304dd5dd81902916ce76719efec493fff0f08fd824` | `2d3e2dcef248bae2f861df304dd5dd81902916ce76719efec493fff0f08fd824` | yes |
| `results/assistant/model_choice_rule_v1_10.txt` | `4f8ea173b4df5713b488e63163ecf862e28310855a364d76dd49264817dc83e0` | `4f8ea173b4df5713b488e63163ecf862e28310855a364d76dd49264817dc83e0` | yes |
| `prompts/assistant_system_v1_8.txt` | `ea5b2e18beb4445ec0938efdd916ad70841c855b746cc9332f161d20f232b6e3` | `ea5b2e18beb4445ec0938efdd916ad70841c855b746cc9332f161d20f232b6e3` | yes |
| `prompts/assistant_system_v1_9.txt` | `e84ebeb51ae6d6db67498f70b7f92115bb62ccd2eb79174d38755448845f24fd` | `e84ebeb51ae6d6db67498f70b7f92115bb62ccd2eb79174d38755448845f24fd` | yes |
| `results/real_cascade/ (57 files, sha256 of the sorted sha256sum list)` | `e2ea2528cf781846c2dbdacef92049ee100066a23d53217a6e0b7c8b950c9fd3` | `e2ea2528cf781846c2dbdacef92049ee100066a23d53217a6e0b7c8b950c9fd3` | yes |

**Hard constraints, checked before and after:**

- **No git commit, push, checkout, reset or stash.** HEAD is `cf0b318b839607628d4d3ecf80611144c686eea4 2026-12-03T14:38:13+03:00`, as at Phase 0. Nothing is staged (`git diff --cached` empty).
- **results/real_cascade/ and events_real_run.jsonl not touched.** Hashes are equal (table above).
- **No PATCH calls.** The API log `run_log_assistant_dev_v1_10_api.txt` has 430 request lines, methods ['GET'].
- **Event statuses identical.** Before and after: True (sha256 `71d81f4ff31645bfaae1af985e0954a7ec442a44a017c71878046f00f4bf79cf`; {'unverified': 401}).
- **Forbidden copies.** No `.env`, PDF, venv, `*.npz`, `tracks*.jsonl` or corpus raw/text/chunks file is newer than Phase 0 (none found). Nothing was staged.
- **Held-out questions.** `heldout_questions_v1.json` was not run and is unchanged.
- **Frozen inputs.** `dev_questions_assistant_v2.json`, `scenario_questions_w13_v1.json`, `scenario_events_w13_v1.json` and `model_choice_rule_v1_9.txt` are unchanged.
- **Old scenario set.** s1–s20 were not run. The two new scenario folders hold traces for s21–s40 only (20 ids), and no folder of this round used `scenario_questions_w13_v1.json`.
- **Ollama models.** No model was pulled, created, copied or deleted. Only `ollama stop` was used. The /api/tags digests at the end: {'qwen3:4b': '359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7', 'qwen3:4b-instruct-2507-q4_K_M': '0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0'}.
- **Older run folders, archives and reports.** None was edited: the older-file list hash is equal, and no older file is newer than Phase 0.
- **Shell.** Bash commands ran in Git Bash, not WSL. `final_checks110.py` asserts that the bash it calls is the Git Bash executable.
- **-np 4.** All 2 llama-server command lines of this round have -np 4 (section 1).

**Shutdown** (`run_log_v1_10_shutdown.txt`):

```text
shutdown 2026-12-17T06:14:53+03:00
event API: background task bqj38qefn (uvicorn on port 8000, started in Phase 0) stopped with the task stop tool
curl /health exit 7 (7 = connection refused)
uvicorn processes still running: 1
ollama ps before:
NAME        ID              SIZE      PROCESSOR          CONTEXT    RUNNER      UNTIL              
qwen3:4b    359d7dd4bcda    7.9 GB    22%/78% CPU/GPU    8192       llamacpp    9 minutes from now    
command: ollama stop qwen3:4b
exit 0
ollama ps after:
NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL 
GPU memory used: 0 MiB
re-check 2026-12-17T06:15:09+03:00: Get-CimInstance Win32_Process filtered on 'uvicorn src.event_service.api:app' returned no process. The count of 1 above was the checking powershell.exe itself, whose command line contains the search text. Port 8000 refuses connections.
curl /health exit 7
```

