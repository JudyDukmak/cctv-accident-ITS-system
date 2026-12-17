# Assistant v1.8: dev run report

## Pre-registered decision rule (recorded before Phase 4)

`results/assistant/model_choice_rule_v1_8.txt` sha256 `76d8bcaa742cf51c4ecbe1e9215a626098f1ab663f5d213df83271eb097c13d2`, recorded 2026-12-14T16:58:35+03:00, before any Phase 4 model call (no `dev_runs_v1_8*` folder existed).

## Summary

- v1.8 INSTRUCT (`qwen3:4b-instruct-2507-q4_K_M`): system **24/45**, model **15/39**, valid 30/45, mean 33.2 s per question run.
- v1.8 THINKING (`qwen3:4b`, num_ctx 8192): system **32/45**, model **26/39**, valid 41/45, mean 190.6 s per question run; 15 of 123 calls over num_ctx (prompt + eval).
- Reference: v1.4 THINKING system 30/45, v1.7 INSTRUCT system 18/45 (stored runs, earlier code).
- Decision under the pre-registered rule (`model_choice_rule_v1_8.txt`): **THINKING** (`qwen3:4b`): the system scores differ by 8 of 45 (more than 3), so the higher system score decides. The rule itself says this choice is provisional, because v1.8 was designed on these development questions.
- Phase 0 found `-np 4` (not `-np 1`), so THINKING ran with num_ctx 8192 instead of 16384.

## 1. Phase 0 checks

| check | result |
|---|---|
| `heldout_questions_v1.json` sha256 | `1bd00decaf5c14b2b89f8435fe6e2e951b1bd6339bf950d90edafbcad7482e88` (= 1bd00dec…) |
| `dev_questions_assistant_v2.json` sha256 | `776ac30c5b3334605c94eeb59b0b73433697c7517806b64b570bfbec3d8a6eb2` (= 776ac30c…) |
| `dev_event_ids.json` sha256 | `2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245` |
| `results/event_service/events_real_run.jsonl` sha256 | `dbdc8cca07f5404a64975b0d5136d313260a8e786e21c8e244e1ee87dbb72e01` |
| `results/real_cascade/` | 57 files; sha256 of the sorted per-file sha256 list `e2ea2528cf781846c2dbdacef92049ee100066a23d53217a6e0b7c8b950c9fd3` |
| Ollama version | `ollama --version`: `ollama version is 0.40.22`; `/api/version`: `{"version":"0.40.22"}` |
| `/api/tags` digests | THINKING `qwen3:4b` `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`; INSTRUCT `qwen3:4b-instruct-2507-q4_K_M` `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` (both as expected) |
| Ollama server log | `%LOCALAPPDATA%\Ollama\server.log` (server started 2026-12-14T16:41:21+03:00); its `server config` line shows `OLLAMA_NUM_PARALLEL:4`; the User environment variable `OLLAMA_NUM_PARALLEL` read `4` at check time |
| newest llama-server command line at check time | `server-1.log` line 14867, 2026-12-14T14:20:29: `… llama-server.exe --model …sha256-85e4a5b7… --port 64413 --host 127.0.0.1 --no-webui --offline -c 32768 -np 4 --log-verbosity 4 --no-log-prefix --no-log-timestamps --load-mode none --flash-attn auto -b 512 -ub 512 --context-shift --keep 4` |
| `-np 1`? | **No: `-np 4`.** As instructed, the run continued and THINKING used **num_ctx 8192 instead of 16384** (runner `MODELS["thinking"]`). The command lines of the runs themselves (server.log lines 26 and 8479) also show `-c 32768 -np 4 … --context-shift --keep 4`, `n_ctx_seq = 8192`. |
| test suite | `python -m pytest tests` (`.venv-event-service`): **259 passed** (`run_log_pytest_v1_8_phase0.txt`) |

Hard constraints, checked before and after (details in section 9):

- [x] No git commit, push, checkout, reset or stash was run; `git diff --cached` is empty
- [x] `results/real_cascade/` and `events_real_run.jsonl` unchanged (hashes below); no PATCH call was made; event statuses via GET /events before and after: identical (401 events, all unverified)
- [x] No copy of .env, PDFs, venvs, *.npz, tracks*.jsonl, corpus/raw, corpus/text or corpus/chunks was created or staged (find over the repo, venvs and .git pruned, for such files newer than the Phase 0 log: none)
- [x] `heldout_questions_v1.json` was not run and is unchanged
- [x] `dev_questions_assistant_v2.json` sha256 776ac30c… before and after
- [x] No Ollama model was pulled, created, copied or deleted; only `qwen3:4b` and `qwen3:4b-instruct-2507-q4_K_M` were loaded (`ollama stop` only unloads)
- [x] Older run folders, archives and reports were not edited (find results/ -newer the Phase 0 pytest log, excluding the v1.8 and Phase 1 files: no other file; archives v1.4, v1.6, v1.7 `sha256sum -c`: 7/7, 7/7, 7/7 OK)

## 2. Diagnosis (Phase 1)

Files: `dev_v1_7_questions_and_answers.md` (15 questions; run 1 final answer and tool calls; 25 answer blocks and 15 tool-call lines read back equal to the source; runs 2 and 3 identical to run 1 for 9 of 15 questions) and `quote_rejection_diagnosis_v1_7.md` (method, all 51 quote problems, excerpts). Every attempt was rebuilt with the report.py of its version and the rebuilt problems equal the stored ones (v1.7 81/81 attempts, v1.4 59/59).

| cause | v1.7 INSTRUCT | v1.4 THINKING |
|---|---|---|
| SHORT_BUT_WHOLE_SENTENCE | 13 | 1 |
| SHORT_FRAGMENT | 0 | 0 |
| WRONG_CHUNK | 6 | 1 |
| FORMAT_MISMATCH | 3 | 1 |
| STITCHED | 4 | 0 |
| PARAPHRASE | 0 | 0 |
| OVERLAP_FAIL | 6 | 10 |
| OTHER | 6 | 0 |
| total | 38 | 13 |

Counts are per problem and per run (the same problem in runs 1-3 counts 3 times); unique problems: v1.7 15, v1.4 11. The only FORMAT_MISMATCH transform that matched was list markers (4 of 4); no dash, quote or whitespace difference was found.

Examples (3 per cause where there are 3; quotes copied from the traces):

**SHORT_BUT_WHOLE_SENTENCE**

- #3 v1.7 (INSTRUCT) d1 run 1 attempt 2 step 6, cites `SSP-FOG-2010#p007#c06`: quote “Notify dispatch immediately.” — step “Notify dispatch immediately.”. 3 words.
- #10 v1.7 (INSTRUCT) h8 run 1 attempt 1 step 5, cites `SSP-FOG-2010#p007#c05`: quote “Set up TTCs.” — step “Set up TTCs.”. 3 words.
- #42 v1.4 (THINKING) d2 run 1 attempt 2 step 0, cites `SSP-FOG-2010#p009#c03`: quote “Prevent secondary crashes by warning approaching traffic” — step “Prevent secondary crashes by warning approaching traffic”. 7 words.

**SHORT_FRAGMENT**: none in either run set.

**WRONG_CHUNK**

- #11 v1.7 (INSTRUCT) h8 run 1 attempt 1 step 6, cites `TIM-PR-HAZMAT-2008#p009#c07`: quote “Take quick action to contain or absorb spilled vehicle fluids.” — step “Take quick action to contain or absorb spilled vehicle fluids.”. found verbatim in SSP-FOG-2010#p007#c05.
- #26 v1.7 (INSTRUCT) h8 run 2 attempt 2 step 5, cites `TIM-PR-HAZMAT-2008#p009#c07`: quote “Take quick action to contain or absorb spilled vehicle fluids.” — step “Take quick action to contain or absorb spilled vehicle fluids.”. found verbatim in SSP-FOG-2010#p007#c05.
- #48 v1.4 (THINKING) a1 run 3 attempt 1 step 0, cites `FMOH-CH10#p001#c10`: quote “Verification through closed-circuit television (CCTV) cameras or video from other sources is extremely useful because it eliminates the time needed to send a person to the scene for verification.” — step “The operator must verify unverified events using CCTV footage”. found verbatim in TIM-PR-INFO-2008#p006#c00.

**FORMAT_MISMATCH**

- #6 v1.7 (INSTRUCT) d2 run 1 attempt 2 step 0, cites `SSP-FOG-2010#p009#c03`: quote “Set up emergency temporary traffic controls. Prevent secondary crashes by warning approaching traffic.” — step “Establish emergency temporary traffic controls to manage the flow of traffic and warn approaching drivers of the hazard.”. found after: list markers.
- #20 v1.7 (INSTRUCT) d2 run 2 attempt 2 step 0, cites `SSP-FOG-2010#p009#c03`: quote “Set up emergency temporary traffic controls. Prevent secondary crashes by warning approaching traffic.” — step “Establish emergency temporary traffic controls to manage the flow of traffic and warn approaching drivers of the hazard.”. found after: list markers.
- #44 v1.4 (THINKING) d4 run 1 attempt 1 step 0, cites `TMC-OPS-HB#p115#c00`: quote “Detected incidents are those for which the operator has firsthand knowledge including: Visual detection via CCTV” — step “Detected incidents are those for which the operator has firsthand knowledge including: Visual detection via CCTV”. found after: list markers.

**STITCHED**

- #8 v1.7 (INSTRUCT) d5 run 1 attempt 2 step 0, cites `TIM-HB-2010#p063#c00`: quote “Driver Removal or "Move It" Laws require motorists involved in a crash to move their vehicles out of a lane and off the road to avoid blocking traffic when: The crash has not resulted in any apparent injuries or fatalities. There appears to be only property damage. One or more lanes are blocked by the vehicles involved in the crash.” — step “Driver Removal or "Move It" Laws require motorists involved in a crash to move their vehicles out of a lane and off the road to avoid blocking traffic when: The crash has not resulted in any apparent injuries or fatalities. There appears to be only property damage. One or more lanes are blocked by the vehicles involved in the crash.”. pieces: 'driver removal or "move it" laws' + 'require motorists involved in a crash to move their vehicles out of a lane and off the road to avoid blocking traffic when: the crash has not resulted in any apparent injuries or fatalities. there appears to be only property damage. one or more lanes are blocked by the vehicles involved in the crash.'.
- #12 v1.7 (INSTRUCT) h8 run 1 attempt 1 step 9, cites `SSP-FOG-2010#p007#c05`: quote “Maintain a sense of urgency at the scene: do not sit in your vehicle. Sweep debris, manually direct traffic, or assist with lane clearance.” — step “Maintain a sense of urgency at the scene and remain productive.”. pieces: 'maintain a sense of urgency at the scene:' + 'do not sit in your vehicle. sweep debris, manually direct traffic, or assist with lane clearance.'.
- #22 v1.7 (INSTRUCT) d5 run 2 attempt 2 step 0, cites `TIM-HB-2010#p063#c00`: quote “Driver Removal or "Move It" Laws require motorists involved in a crash to move their vehicles out of a lane and off the road to avoid blocking traffic when: The crash has not resulted in any apparent injuries or fatalities. There appears to be only property damage. One or more lanes are blocked by the vehicles involved in the crash.” — step “Driver Removal or "Move It" Laws require motorists involved in a crash to move their vehicles out of a lane and off the road to avoid blocking traffic when: The crash has not resulted in any apparent injuries or fatalities. There appears to be only property damage. One or more lanes are blocked by the vehicles involved in the crash.”. pieces: 'driver removal or "move it" laws' + 'require motorists involved in a crash to move their vehicles out of a lane and off the road to avoid blocking traffic when: the crash has not resulted in any apparent injuries or fatalities. there appears to be only property damage. one or more lanes are blocked by the vehicles involved in the crash.'.

**PARAPHRASE**: none in either run set.

**OVERLAP_FAIL**

- #2 v1.7 (INSTRUCT) a7 run 1 attempt 1 step 1, cites `TSM-CH8-2026#p388#c00`: quote “deploy a cone taper. For minimum taper length see 8.6.11 and 8.6.12.” — step “Deploy a cone taper to gradually move traffic out of its normal path, beginning in the shoulder lane.”. overlap 0.27.
- #40 v1.4 (THINKING) d1 run 1 attempt 1 step 0, cites `SSP-FOG-2010#p007#c06`: quote “At the scene of a truck crash where there is a spill or leak of an unidentified cargo, especially a placarded load, use the following guidance:” — step “Notify dispatch immediately.”. overlap 0.00.
- #49 v1.4 (THINKING) a1 run 3 attempt 1 step 0, cites `FMOH-CH10#p001#c10`: quote “Verification through closed-circuit television (CCTV) cameras or video from other sources is extremely useful because it eliminates the time needed to send a person to the scene for verification.” — step “The operator must verify unverified events using CCTV footage”. overlap 0.17.

**OTHER**

- #1 v1.7 (INSTRUCT) a7 run 1 attempt 1 step 3, cites `TSM-CH8-2026#p388#c00`: quote “place additional \'keep left/right\' signs along the taper.” — step “Place additional 'keep left/right' signs along the taper to guide traffic effectively.”. near-verbatim: delete quote '\\' chunk ''; delete quote '\\' chunk ''.
- #9 v1.7 (INSTRUCT) d6 run 1 attempt 2 step 1, cites `TIM-PR-TC-2008#p005#c04`: quote “As of 2003, 14 states had passed authority removal (hold harmless) laws. These laws establish the authority of designated public agencies, including departments of transportation and state, county, and local law enforcement, to remove or cause to remove: - Driver-attended disabled or wrecked vehicles, - Spilled cargo or personal property blocking a travel lane.” — step “As of 2003, 14 states had passed authority removal (hold harmless) laws. These laws establish the authority of designated public agencies, including departments of transportation and state, county, and local law enforcement, to remove or cause to remove: - Driver-attended disabled or wrecked vehicles, - Spilled cargo or personal property blocking a travel lane.”. near-verbatim: replace quote '.' chunk ','.
- #15 v1.7 (INSTRUCT) a7 run 2 attempt 1 step 3, cites `TSM-CH8-2026#p388#c00`: quote “place additional \'keep left/right\' signs along the taper.” — step “Place additional 'keep left/right' signs along the taper to guide traffic effectively.”. near-verbatim: delete quote '\\' chunk ''; delete quote '\\' chunk ''.

Notes: #20 is the same quote as #6 in run 2, #22 the same as #8 in run 2, #15 the same as #1 in run 2, #26 the same as #11 in run 2 (attempt 2). In #8/#22 the second piece is found only after list markers are removed (the passage has a bullet `•` where the quote has none). #1 is the model's `\'` (a backslash kept before each apostrophe); #9 is the passage's `,` written as `.` at the end of the quote.

## 3. Code changes (Phase 2)

Archive first: `results/assistant/archive_assistant_v1_7_code/` (`__init__.py`, `graph.py`, `report.py`, `tools.py`, `run_assistant_dev.py`, `test_assistant_graph.py`, `assistant_system_v1_7.txt`) with `SHA256SUMS.txt`; `sha256sum -c` 7/7 OK at creation and again at the end; each file `cmp`-equal to its source at creation.

One config dict: `src/assistant/graph.py:81` `FLAGS = {F1: True, F2: True, F3: True, F4: True, F5: True}` (names in `src/assistant/report.py:135-137`); `build_graph(flags=...)` overrides; every validate record lists the flags, and `summary.json` `meta.flags` records them for every run.

| change | code | what it does |
|---|---|---|
| F1 short whole-unit quote | `report.py:408` `text_units`, `:423` `whole_unit`, `:637` (rule 7) | a quote under 8 words is accepted only if, after normalisation and without trailing `. ! ? ; : ,`, it equals a complete unit of a cited passage it was found in (units split at line breaks, list markers and `. ! ?` + space); rule 8 still applies; accepted steps are recorded (`short_whole_unit_quotes`) |
| F2 chunk re-attribution | `report.py:430` `reattribute_chunks`, called at `:767` before quote repair | a step whose cited chunk_ids were all returned, whose quote is in none of them but in exactly one other passage returned in the run (same normalisation), gets `chunk_ids = [that id]`; record `{question_id, step_index, old_chunk_ids, new_chunk_id}` in the validate record (`chunk_reattribution`) and in `summary.json` rows (`chunk_reattributions`); 0 or 2+ passages, or an unreturned cited id: no change |
| F3 list-marker normalisation | `report.py:395` `without_list_markers`, `:402` `quote_norm` | only list markers (Phase 1 found no other FORMAT_MISMATCH character): markers `- • * ▪ ● ◦ ‣ ∙ ·`, `1.`, `1)` at a line start or after `. ! ? : ;` inside a line are removed from quote and passage, then `normalise_quote`; used by rule 7, F1, F2 |
| F4 intent-triggered code search | `graph.py:89` `F4_NOTE`, `:246` (report node) | first attempt has a step citing a chunk_id and search_procedures was not called in the run: the code calls `search_procedures(query=question, k=3)` before the retry; the results are shown as a tool turn, the retry message adds F4_NOTE ("…the chunk_ids your procedure steps cite are invalid…"); tool record `code_search: true`, `code_search_reason: "invalid_chunk_without_search"` (`:203`); not counted as the model's own search. The v1.5 search (`search_not_called`) takes precedence; at most one code search per run |
| F5 rollover rule (validator rule 9) | `report.py:145` `ROLL_ALLOWED_RES`, `:154` `ROLL_CLAIM_RES`, `:168` `ROLLOVER_PROBLEM`, `:455` `rollover_claim`, `:699` (rule 9); rule table in the module docstring `:74` | for an event named in the question whose stored rollover is not_predicted (null), observed_facts and interpretation may not state that a rollover did or did not happen (negation/affirmation patterns with rollover / rolled over / overturned); allowed phrases (not predicted / not detected / not available, does not detect or predict, whether a rollover…) are cut out first, then the claim patterns are matched; problem text ends with "write that rollover is not predicted by the system…" |
| per-model runner | `scripts/run_assistant_dev.py:98` `MODELS`, `:330` `--model` (required), `:369` meta, `:458` `v18_row_fields`; `graph.py:148` `call_facts`, `:172` `build_graph(num_predict=…)`, `:329` `make_llm(num_predict, think)` | INSTRUCT num_ctx 8192, num_predict 2048, think false; THINKING num_ctx 8192 (Phase 0), num_predict 8192, think false (sent because `/api/show` lists the thinking capability, as in v1.4); per call: prompt_eval_count, eval_count, done_reason, context_check, prompt_plus_eval, over_num_ctx (trace and `summary.json` rows `calls`) |
| prompt | `prompts/assistant_system_v1_8.txt`, `graph.py:79` | byte-identical to v1_7 (sha256 ea5b2e18…; `cmp` equal); F5 needed no prompt sentence, so there is no diff |

Unchanged from v1.7: 2 report attempts, 6 tool rounds, k minimum 3, overlap 0.5, temperature 0, seed 0, design B2, quote repair, retry merge, the v1.5 code search, the v1.6 length-cut rule.

Tests: `tests/test_assistant_graph.py` gains 25 v1.8 test functions = **55 test cases** (from line 1582), each change with a negative case (F1 fragments and rule 8; F2 with 0 or 2 other passages, an unreturned id, flag off; F3 keeps an en dash difference; F4 not after a model search, without steps, with the flag off, and v1.5 precedence; F5 allowed wordings, flag off, unnamed event, stored value, not_available). Four v1.7 tests that pinned v1.7 constants were updated (header text, prompt name, `S.MODEL`/`S.DIGEST` → `S.MODELS`): lines 1511, 1532, 1548, 1569. `python -m pytest tests`: **314 passed** (`run_log_pytest_v1_8.txt`; before the change 259).

## 4. Offline replay (Phase 2 step 5)

Stored report attempts through the v1.8 validator, no model calls (`replay_dev_v1_7_and_v1_4_traces_v1_8_validator.txt`). `off` = v1.8 code with every flag off (= the v1.7 validator); `on` = F1, F2, F3, F5 on. **F4 cannot be replayed offline**: it changes what the model sees before the retry. When a flag makes a stored attempt 1 invalid that was valid, there is no stored retry to replay, so the run ends invalid.

**v1.7 INSTRUCT**: stored valid 30/45, off 30/45, on 36/45; single flags F1 36/45, F2 32/45, F3 30/45, F5 27/45.

| q | runs | stored | off | on | what changed (off → on) |
|---|---|---|---|---|---|
| a1 | 3 | 3/3 | 3/3 | 3/3 | - |
| a2 | 3 | 3/3 | 3/3 | 3/3 | - |
| a3 | 3 | 3/3 | 3/3 | 3/3 | - |
| a4 | 3 | 3/3 | 3/3 | 3/3 | - |
| a5 | 3 | 3/3 | 3/3 | 0/3 | att1 added [F5]: observed_facts[0] states whether a rollover happened ('did not involve; att2 added [F5]: observed_facts[0] states whether a rollover happened ('did not involve |
| a6 | 3 | 3/3 | 3/3 | 3/3 | - |
| a7 | 3 | 3/3 | 3/3 | 3/3 | - |
| a8 | 3 | 3/3 | 3/3 | 3/3 | - |
| h8 | 3 | 0/3 | 0/3 | 3/3 | att1 F1 accepted short whole-unit quotes at steps [5]; att1 removed [F1]: applicable_procedure[5]: the quote is shorter than 8 words; copy a sup; att1 removed [F2]: applicable_procedure[6]: the quote is not found in the cited passage; ; att2 F1 accepted short whole-unit quotes at steps [5]; att2 removed [F1]: applicable_procedure[5]: the quote is shorter than 8 words; copy a sup; att2 removed [F2]: applicable_procedure[5]: the quote is not found in the cited passage; ; att2 removed [F2]: applicable_procedure[6]: the quote is not found in the cited passage; ; attempts replayed: off 2, on 1; F2 re-attributions in 4 attempt(s) |
| d1 | 3 | 0/3 | 0/3 | 3/3 | att2 F1 accepted short whole-unit quotes at steps [6, 13]; att2 removed [F1]: applicable_procedure[13]: the quote is shorter than 8 words; copy a su; att2 removed [F1]: applicable_procedure[6]: the quote is shorter than 8 words; copy a sup |
| d2 | 3 | 0/3 | 0/3 | 3/3 | att1 F1 accepted short whole-unit quotes at steps [0]; att1 removed [F1]: applicable_procedure[0]: the quote is shorter than 8 words; copy a sup; att2 removed [F3]: applicable_procedure[0]: the quote is not found in the cited passage; ; att2 removed [combination]: applicable_procedure[0]: the step says things its quote does not suppo; attempts replayed: off 2, on 1 |
| d3 | 3 | 3/3 | 3/3 | 3/3 | - |
| d4 | 3 | 3/3 | 3/3 | 3/3 | - |
| d5 | 3 | 0/3 | 0/3 | 0/3 | - |
| d6 | 3 | 0/3 | 0/3 | 0/3 | - |

**v1.4 THINKING**: stored valid 37/45, off 37/45, on 39/45; single flags F1 38/45, F2 37/45, F3 38/45, F5 37/45.

| q | runs | stored | off | on | what changed (off → on) |
|---|---|---|---|---|---|
| a1 | 3 | 2/3 | 2/3 | 2/3 | att1 removed [F2]: applicable_procedure[0]: the quote is not found in the cited passage; ; F2 re-attributions in 1 attempt(s) |
| a2 | 3 | 3/3 | 3/3 | 3/3 | - |
| a3 | 3 | 3/3 | 3/3 | 3/3 | - |
| a4 | 3 | 3/3 | 3/3 | 3/3 | - |
| a5 | 3 | 3/3 | 3/3 | 3/3 | - |
| a6 | 3 | 3/3 | 3/3 | 3/3 | - |
| a7 | 3 | 3/3 | 3/3 | 3/3 | - |
| a8 | 3 | 3/3 | 3/3 | 3/3 | - |
| h8 | 3 | 3/3 | 3/3 | 3/3 | - |
| d1 | 3 | 2/3 | 3/3 | 3/3 |  (stored ≠ off: the v1.5–v1.7 code changes) |
| d2 | 3 | 0/3 | 0/3 | 1/3 | att2 F1 accepted short whole-unit quotes at steps [0]; att2 removed [F1]: applicable_procedure[0]: the quote is shorter than 8 words; copy a sup |
| d3 | 3 | 3/3 | 3/3 | 3/3 | - |
| d4 | 3 | 3/3 | 2/3 | 3/3 | att1 removed [F3]: applicable_procedure[0]: the quote is not found in the cited passage; ; att2 removed [combination]: the JSON does not match the report schema: applicable_procedure.0.chun; attempts replayed: off 2, on 1 (stored ≠ off: the v1.5–v1.7 code changes) |
| d5 | 3 | 0/3 | 0/3 | 0/3 | - |
| d6 | 3 | 3/3 | 3/3 | 3/3 | - |

Per run, the replay file lists the exact problems removed or added and which single flag causes each.

## 5. Main table (per question, 3 runs each)

Columns: system / model = pass counts (model n/a where the question has no model score); valid = runs with a valid report; tools = runs passing the tools check (in brackets: tool calls made by the model itself, prefetch and code searches excluded, summed over the 3 runs); mean time = s per question run; retries = runs with a second report attempt; F2 = chunk re-attributions; F4 = code searches with reason `invalid_chunk_without_search`; F5 = rule 9 problems (all attempts); overflow = model/report calls with prompt_eval_count + eval_count > the run's num_ctx (8192 in all four); length = calls with done_reason `length`. `–` = the change is not in that code. v1.4 and v1.7 are the stored runs (v1.4: v0 prompt, no num_predict; v1.7: v1.7 code).

| q | config | system | model | valid | tools (own calls) | mean time s | retries | F2 | F4 | F5 | overflow | length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a1 | v1.4 THINKING | 2/3 | 2/3 | 2/3 | 3/3 (3) | 349.9 | 1 | – | – | – | 4 | 0 |
| a1 | v1.7 INSTRUCT | 0/3 | 0/3 | 3/3 | 0/3 (0) | 49.2 | 3 | – | – | – | 0 | 0 |
| a1 | v1.8 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 65.4 | 3 | 0 | 3 | 0 | 0 | 0 |
| a1 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 319.8 | 2 | 0 | 0 | 0 | 3 | 0 |
| a2 | v1.4 THINKING | 2/3 | 3/3 | 3/3 | 3/3 (3) | 279.8 | 0 | – | – | – | 2 | 0 |
| a2 | v1.7 INSTRUCT | 0/3 | 0/3 | 3/3 | 0/3 (0) | 43.6 | 3 | – | – | – | 0 | 0 |
| a2 | v1.8 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 57.2 | 3 | 0 | 3 | 0 | 0 | 0 |
| a2 | v1.8 THINKING | 2/3 | 2/3 | 2/3 | 3/3 (4) | 347.7 | 1 | 0 | 0 | 0 | 4 | 1 |
| a3 | v1.4 THINKING | 2/3 | 2/3 | 3/3 | 3/3 (0) | 168.1 | 0 | – | – | – | 1 | 0 |
| a3 | v1.7 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (0) | 29.1 | 0 | – | – | – | 0 | 0 |
| a3 | v1.8 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (0) | 29.9 | 0 | 0 | 0 | 0 | 0 | 0 |
| a3 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (0) | 274.3 | 0 | 0 | 0 | 0 | 2 | 0 |
| a4 | v1.4 THINKING | 3/3 | n/a | 3/3 | 3/3 (0) | 96.7 | 0 | – | – | – | 0 | 0 |
| a4 | v1.7 INSTRUCT | 3/3 | n/a | 3/3 | 3/3 (0) | 12.1 | 0 | – | – | – | 0 | 0 |
| a4 | v1.8 INSTRUCT | 3/3 | n/a | 3/3 | 3/3 (0) | 12.4 | 0 | 0 | 0 | 0 | 0 | 0 |
| a4 | v1.8 THINKING | 3/3 | n/a | 3/3 | 3/3 (0) | 101.6 | 0 | 0 | 0 | 0 | 0 | 0 |
| a5 | v1.4 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (0) | 126.7 | 0 | – | – | – | 0 | 0 |
| a5 | v1.7 INSTRUCT | 0/3 | 0/3 | 3/3 | 3/3 (0) | 15.9 | 3 | – | – | – | 0 | 0 |
| a5 | v1.8 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (0) | 16.4 | 3 | 0 | 0 | 3 | 0 | 0 |
| a5 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (0) | 146.2 | 0 | 0 | 0 | 0 | 0 | 0 |
| a6 | v1.4 THINKING | 3/3 | n/a | 3/3 | 3/3 (0) | 71.4 | 0 | – | – | – | 0 | 0 |
| a6 | v1.7 INSTRUCT | 3/3 | n/a | 3/3 | 3/3 (0) | 5.4 | 0 | – | – | – | 0 | 0 |
| a6 | v1.8 INSTRUCT | 3/3 | n/a | 3/3 | 3/3 (0) | 5.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| a6 | v1.8 THINKING | 3/3 | n/a | 3/3 | 3/3 (0) | 72.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| a7 | v1.4 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 230.3 | 1 | – | – | – | 0 | 0 |
| a7 | v1.7 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (3) | 43.9 | 3 | – | – | – | 0 | 0 |
| a7 | v1.8 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (3) | 44.1 | 3 | 0 | 0 | 0 | 0 | 0 |
| a7 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 199.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| a8 | v1.4 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (0) | 69.1 | 0 | – | – | – | 0 | 0 |
| a8 | v1.7 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (0) | 10.2 | 3 | – | – | – | 0 | 0 |
| a8 | v1.8 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (0) | 10.3 | 3 | 0 | 0 | 0 | 0 | 0 |
| a8 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (0) | 67.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| h8 | v1.4 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 134.6 | 0 | – | – | – | 0 | 0 |
| h8 | v1.7 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (3) | 88.5 | 3 | – | – | – | 0 | 0 |
| h8 | v1.8 INSTRUCT | 3/3 | 3/3 | 3/3 | 3/3 (3) | 65.9 | 1 | 4 | 0 | 0 | 0 | 0 |
| h8 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 162.7 | 0 | 0 | 0 | 0 | 0 | 0 |
| d1 | v1.4 THINKING | 0/3 | 0/3 | 2/3 | 3/3 (3) | 248.5 | 1 | – | – | – | 1 | 0 |
| d1 | v1.7 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 59.2 | 3 | – | – | – | 0 | 0 |
| d1 | v1.8 INSTRUCT | 0/3 | 0/3 | 3/3 | 3/3 (0) | 59.5 | 3 | 0 | 0 | 0 | 0 | 0 |
| d1 | v1.8 THINKING | 0/3 | 0/3 | 3/3 | 3/3 (3) | 281.8 | 0 | 0 | 0 | 0 | 3 | 0 |
| d2 | v1.4 THINKING | 0/3 | 0/3 | 0/3 | 3/3 (3) | 388.7 | 3 | – | – | – | 3 | 0 |
| d2 | v1.7 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (3) | 28.7 | 3 | – | – | – | 0 | 0 |
| d2 | v1.8 INSTRUCT | 0/3 | 0/3 | 3/3 | 3/3 (3) | 24.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| d2 | v1.8 THINKING | 0/3 | 0/3 | 3/3 | 3/3 (3) | 173.3 | 0 | 0 | 0 | 0 | 0 | 0 |
| d3 | v1.4 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 161.2 | 1 | – | – | – | 0 | 0 |
| d3 | v1.7 INSTRUCT | 3/3 | 0/3 | 3/3 | 3/3 (0) | 19.7 | 3 | – | – | – | 0 | 0 |
| d3 | v1.8 INSTRUCT | 3/3 | 0/3 | 3/3 | 3/3 (0) | 20.0 | 3 | 0 | 0 | 0 | 0 | 0 |
| d3 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 202.9 | 0 | 0 | 0 | 0 | 0 | 0 |
| d4 | v1.4 THINKING | 0/3 | 0/3 | 3/3 | 3/3 (3) | 343.7 | 3 | – | – | – | 3 | 0 |
| d4 | v1.7 INSTRUCT | 0/3 | 0/3 | 3/3 | 0/3 (0) | 16.6 | 3 | – | – | – | 0 | 0 |
| d4 | v1.8 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 36.8 | 3 | 0 | 3 | 0 | 0 | 0 |
| d4 | v1.8 THINKING | 0/3 | 0/3 | 3/3 | 3/3 (3) | 123.4 | 0 | 0 | 0 | 0 | 0 | 0 |
| d5 | v1.4 THINKING | 0/3 | 0/3 | 0/3 | 0/3 (0) | 159.5 | 3 | – | – | – | 0 | 0 |
| d5 | v1.7 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 27.7 | 3 | – | – | – | 0 | 0 |
| d5 | v1.8 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 27.7 | 3 | 0 | 0 | 0 | 0 | 0 |
| d5 | v1.8 THINKING | 0/3 | 0/3 | 0/3 | 3/3 (0) | 146.7 | 3 | 0 | 0 | 0 | 0 | 0 |
| d6 | v1.4 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 182.1 | 1 | – | – | – | 0 | 0 |
| d6 | v1.7 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 22.4 | 3 | – | – | – | 0 | 0 |
| d6 | v1.8 INSTRUCT | 0/3 | 0/3 | 0/3 | 3/3 (0) | 22.6 | 3 | 0 | 0 | 0 | 0 | 0 |
| d6 | v1.8 THINKING | 3/3 | 3/3 | 3/3 | 3/3 (3) | 240.1 | 0 | 0 | 0 | 0 | 3 | 0 |

## 6. Totals and decision

| | v1.4 THINKING | v1.7 INSTRUCT | v1.8 INSTRUCT | v1.8 THINKING |
|---|---|---|---|---|
| system score | 30/45 | 18/45 | 24/45 | 32/45 |
| system per run (1, 2, 3) | 9, 11, 10 | 6, 6, 6 | 8, 8, 8 | 10, 11, 11 |
| questions with the same pass/fail in all 3 runs | 12/15 | 15/15 | 15/15 | 14/15 |
| model score | 25/39 | 9/39 | 15/39 | 26/39 |
| valid | 37/45 | 30/45 | 30/45 | 41/45 |
| tools check | 42/45 | 36/45 | 45/45 | 45/45 |
| model's own tool calls | 27 | 9 | 9 | 28 |
| mean / max time per question run | 200.7 s / 439.1 s | 31.5 s / 90.7 s | 33.2 s / 82.3 s | 190.6 s / 494.1 s |
| runs with a retry | 14/45 | 36/45 | 31/45 | 6/45 |
| F1 short whole-unit quotes accepted | – | – | 13 | 0 |
| F2 re-attributions | – | – | 4 | 0 |
| F4 code searches | – | – | 9 | 0 |
| v1.5 code searches (search_not_called) | – | 12 | 12 | 3 |
| F5 rule-9 problems | – | – | 3 | 0 |
| model + report calls | 131 | 135 | 130 | 123 |
| calls over num_ctx (prompt + eval) | 14 | 0 | 0 | 15 |
| calls with done_reason length | 0 | 0 | 0 | 1 |
| calls with a think tag | 131 | 0 | 0 | 122 |
| eval_count mean / max | 2391 / 7855 | 355 / 1645 | 362 / 1645 | 2404 / 8192 |
| max prompt + eval | 11322 | 5875 | 5512 | 14231 |

- v1.8 INSTRUCT: server.log lines 400–8467: 131 llama-server tasks, n_ctx_slot [8192], **0 context-shift lines** (0 tasks), 0 tasks ended with `truncated = 1`. GPU used before 5991 MiB, after warm-up 5991 MiB, after the run 5993 MiB; ollama ps [{'name': 'qwen3:4b-instruct-2507-q4_K_M', 'size': 7860303951, 'size_vram': 6150391069, 'context_length': 8192}].
- v1.8 THINKING: server.log lines 8474–20116: 124 llama-server tasks, n_ctx_slot [8192], **16 context-shift lines** (15 tasks), 15 tasks ended with `truncated = 1`. GPU used before 0 MiB, after warm-up 5975 MiB, after the run 5993 MiB; ollama ps [{'name': 'qwen3:4b', 'size': 7860303951, 'size_vram': 6150391069, 'context_length': 8192}].
- THINKING replies: in 122 of 123 v1.8 THINKING model/report calls the reply content holds reasoning text that ends with `</think>` (no opening tag), although think=false was sent; `graph.py` keeps only the text after `</think>` (`strip_think`), as in v1.4 (131 of 131 v1.4 THINKING calls). INSTRUCT: 0 of 130.
- Steps per report: every v1.8 THINKING report (final or last rejected) has 0 or 1 procedure step (30 reports with 1 step, 15 with none); v1.8 INSTRUCT reports have 0–19 steps (144 steps in total). This is why the rating CSVs have 30 and 144 rows.
- THINKING eval_count: mean 2404, max 8192 (= num_predict 8192; this is the one done_reason length call: a2 run 1, report attempt, prompt_eval_count 6039); max prompt + eval 14231. INSTRUCT: mean 362, max 1645.
- GPU memory (nvidia-smi memory.used): after INSTRUCT, `ollama stop qwen3:4b-instruct-2507-q4_K_M` and 0 MiB at 17:25:43 (`run_log_assistant_dev_v1_8_serverlog_marks.txt`); THINKING loaded without a memory failure (0 MiB before, 5975 MiB after warm-up), so no retry was needed (it already used 8192); `ollama ps` during the run: `qwen3:4b` 22%/78% CPU/GPU, context 8192, so part of the model ran on the CPU. At the end (`run_log_v1_8_shutdown.txt`): event API stopped (no listener on port 8000), `ollama stop qwen3:4b`, `ollama ps` empty, GPU memory **0 MiB** at 2026-12-14T19:58:28+03:00; the only GPU process listed was shareitservice.exe (pid 6228, not Ollama).

**Decision under the pre-registered rule** (`model_choice_rule_v1_8.txt`, sha256 76d8bcaa…, recorded before Phase 4): INSTRUCT 24/45, THINKING 32/45; the system scores differ by 8 of 45 (more than 3), so the higher system score decides. **Chosen: THINKING (`qwen3:4b`)**, provisional; the week 13 scenarios are the test.

## 7. Failures that remain (system score)

One line per question and model, from the final attempt of every failed run (rebuilt with v1.8 report.py and the run's flags; rebuilt problems equal the stored ones: INSTRUCT 76/76, THINKING 51/51 attempts). Quote causes use the Phase 1 method.

**v1.8 INSTRUCT**

- **a1** (3/3 runs failed): invalid in 3/3: step 0 PARAPHRASE – quote not in the passage (paraphrase) (3×); step 1 OTHER – quote near-verbatim: insert quote '' chunk '• '; delete quote '.' chunk '' (3×); observed_facts[10] cites event_id evt_000400, which no tool returned in this run (1×)
- **a2** (3/3 runs failed): invalid in 3/3: step 0 OTHER – quote near-verbatim: insert quote '' chunk '• '; delete quote '.' chunk '' (3×)
- **d1** (3/3 runs failed): valid but failed the scorer in 3/3: no accept phrase matched (3×)
- **d2** (3/3 runs failed): valid but failed the scorer in 3/3: no accept phrase matched (3×)
- **d4** (3/3 runs failed): invalid in 3/3: step 1 FORMAT_MISMATCH – quote not found (found with the v1.7 normalisation, not after F3: the passage has the list marker at a line start, the quote has it inline) (3×); step 1 OVERLAP_FAIL – step not supported by its quote (rule 8) (1×)
- **d5** (3/3 runs failed): invalid in 3/3: step 0 STITCHED – quote stitched from 2 pieces of the passage (3×)
- **d6** (3/3 runs failed): invalid in 3/3: step 1 OTHER – quote near-verbatim: replace quote '.' chunk ',' (3×)

Model score only: d3 v1.8 INSTRUCT model 0/3 — the model did not call search_procedures itself (the search was the v1.5 code search).

**v1.8 THINKING**

- **a2** (1/3 runs failed): invalid in 1/3: step 0 OVERLAP_FAIL – step not supported by its quote (rule 8) (1×)
- **d1** (3/3 runs failed): valid but failed the scorer in 3/3: no accept phrase matched (3×)
- **d2** (3/3 runs failed): valid but failed the scorer in 3/3: no accept phrase matched (3×)
- **d4** (3/3 runs failed): valid but failed the scorer in 3/3: no accept phrase matched (3×)
- **d5** (3/3 runs failed): invalid in 3/3: step 0 OTHER – quote near-verbatim: the quote has a space after the em dash (`comply— if`), the passage has none (`comply—if`); F3 does not touch dashes (3×)



F3 effect check (v1.8 INSTRUCT): every attempt re-validated with F3 off (other flags as run): d4 run 1 attempt 2: with F3 on 1 problem(s) only on, 1 only off; valid with F3 off: False; d4 run 2 attempt 2: with F3 on 1 problem(s) only on, 1 only off; valid with F3 off: False; d4 run 3 attempt 2: with F3 on 1 problem(s) only on, 1 only off; valid with F3 off: False
F3 effect check (v1.8 THINKING): every attempt re-validated with F3 off (other flags as run): d4 run 1 attempt 1: with F3 on 0 problem(s) only on, 1 only off; valid with F3 off: False; d4 run 2 attempt 1: with F3 on 0 problem(s) only on, 1 only off; valid with F3 off: False; d4 run 3 attempt 1: with F3 on 0 problem(s) only on, 1 only off; valid with F3 off: False

So for THINKING, F3 made d4 attempt 1 valid in all 3 runs; with F3 off that attempt would have been rejected and retried, and the retry outcome is unknown (not run). d4 fails the system score in all 3 THINKING runs either way ("no accept phrase matched"), so F3 changed THINKING's valid count (41/45) but not its system score (inference for the system score: it assumes a retry would not have passed the accept-phrase check, which d4 failed in every valid run). For INSTRUCT, F3 moved the rejection of d4 from step 0 to step 1; validity is unchanged.

## 8. Threats to validity

- **v1.8 was designed on the development questions.** F1–F5 come from the diagnosis of the dev runs v1.7 and v1.4 on the same 15 questions, and the decision rule uses the same questions. The scores in sections 5–6 are therefore optimistic for these questions; the rule calls the choice provisional and names the week 13 scenarios as the test.
- **The held-out 30/33 belongs to THINKING under v1.3** (`heldout_run_v1_report.md`); it was not re-run under v1.4, v1.7 or v1.8, and `heldout_questions_v1.json` was not run or changed in this session.
- **THINKING calls over the context limit:** 15 of 123 THINKING model/report calls had prompt_eval_count + eval_count > 8192; server.log shows 16 context-shift lines for that run (llama-server shifts the slot and keeps generating; the text before the shift is dropped from the slot). THINKING ran with num_ctx 8192, not the planned 16384, because Ollama used `-np 4` (Phase 0). Calls with done_reason length: 1. num_predict 8192 equals num_ctx 8192, so one long reply can exceed the context by itself. Which THINKING answers would change with 16384 is unknown (not run).
- Temperature 0 and seed 0 did not make the runs byte-identical: 8/15 (INSTRUCT) and 6/15 (THINKING) questions had the same final answer in all 3 runs (the questions-and-answers files); llama-server runs 4 parallel slots (inference: batching can change floating-point results).
- The comparison with v1.4 and v1.7 is between different code (v1.4: v0 prompt, no num_predict, no v1.5–v1.8 changes; v1.7: no F1–F5) as well as different models; only the two v1.8 runs share code, prompt and settings (apart from num_predict 2048 vs 8192).
- F3 removes a list marker at a line start of the passage but not an inline ` - ` that is not after `. ! ? : ;` in the quote; section 7 lists the attempts where this changed a result.
- F5's allowed phrases and claim patterns are regular expressions tested on the phrasings in the stored traces and the unit tests; other phrasings may be misclassified (inference).
- Scores use the automatic scorer v1 only; no human rating was done (the steps-for-rating CSVs have empty rating columns).

## 9. Files and protected-file hashes after the runs

New files:

- `results/assistant/run_log_pytest_v1_8_phase0.txt`
- `results/assistant/run_log_v1_8_phase0_checks.txt`
- `results/assistant/dev_v1_7_questions_and_answers.md`
- `results/assistant/quote_rejection_diagnosis_v1_7.md`
- `results/assistant/archive_assistant_v1_7_code/ (7 files + SHA256SUMS.txt)`
- `prompts/assistant_system_v1_8.txt`
- `results/assistant/run_log_pytest_v1_8.txt`
- `results/assistant/replay_dev_v1_7_and_v1_4_traces_v1_8_validator.txt`
- `results/assistant/model_choice_rule_v1_8.txt`
- `results/assistant/run_log_model_choice_rule_v1_8.txt`
- `results/assistant/run_log_assistant_dev_v1_8_api.txt`
- `results/assistant/run_log_assistant_dev_v1_8_instruct_smoke.txt`
- `results/assistant/dev_runs_v1_8_instruct_smoke/ (d4.json, summary.json, report.txt)`
- `results/assistant/run_log_assistant_dev_v1_8_instruct.txt`
- `results/assistant/dev_runs_v1_8_instruct/ (run1-3, summary.json, report.txt)`
- `results/assistant/run_log_assistant_dev_v1_8_thinking.txt`
- `results/assistant/dev_runs_v1_8_thinking/ (run1-3, summary.json, report.txt)`
- `results/assistant/run_log_assistant_dev_v1_8_serverlog_marks.txt`
- `results/assistant/dev_v1_8_instruct_questions_and_answers.md`
- `results/assistant/dev_runs_v1_8_instruct_readable/ (16 files)`
- `results/assistant/dev_v1_8_instruct_steps_for_rating.csv`
- `results/assistant/run_log_dev_v1_8_instruct_outputs.txt`
- `results/assistant/dev_v1_8_thinking_questions_and_answers.md`
- `results/assistant/dev_runs_v1_8_thinking_readable/ (16 files)`
- `results/assistant/dev_v1_8_thinking_steps_for_rating.csv`
- `results/assistant/run_log_dev_v1_8_thinking_outputs.txt`
- `results/assistant/run_log_dev_v1_8_thinking_outputs_2.txt`
- `results/assistant/run_log_v1_8_shutdown.txt`
- `results/assistant/run_log_v1_8_final_checks.txt`
- `results/assistant/run_log_v1_8_final_checks_2.txt`
- `results/assistant/dev_run_v1_8_report.md`

Changed files (untracked in git, `??`; nothing was committed):

- `src/assistant/report.py (sha256 c20f2014e64dd3491c9966856f182a306e66704b7b0fa4da85d840a52b1502ff)`
- `src/assistant/graph.py (sha256 6b171b8b34412d720c28bb5e6639f55d659d00e10c35943764168a7dbd072ead)`
- `scripts/run_assistant_dev.py (sha256 0def008ec5e74daf32ee216b970c0e3f2a0bfec2e44f3537dc70a2a33dfebff0)`
- `tests/test_assistant_graph.py (sha256 8c98e4e8d13b754a4648536d615ba64aead16d28e85028cd5e264e0cccf8a869)`
- `src/assistant/__init__.py and tools.py: unchanged`

Protected files after the runs:

| file | sha256 before | sha256 after | same |
|---|---|---|---|
| `results/assistant/heldout_questions_v1.json` | `1bd00decaf5c14b2b89f8435fe6e2e951b1bd6339bf950d90edafbcad7482e88` | `1bd00decaf5c14b2b89f8435fe6e2e951b1bd6339bf950d90edafbcad7482e88` | yes |
| `results/assistant/dev_questions_assistant_v2.json` | `776ac30c5b3334605c94eeb59b0b73433697c7517806b64b570bfbec3d8a6eb2` | `776ac30c5b3334605c94eeb59b0b73433697c7517806b64b570bfbec3d8a6eb2` | yes |
| `results/assistant/dev_event_ids.json` | `2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245` | `2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245` | yes |
| `results/event_service/events_real_run.jsonl` | `dbdc8cca07f5404a64975b0d5136d313260a8e786e21c8e244e1ee87dbb72e01` | `dbdc8cca07f5404a64975b0d5136d313260a8e786e21c8e244e1ee87dbb72e01` | yes |
| `results/real_cascade/ (57 files, sha256 of the sorted sha256sum list)` | `e2ea2528cf781846c2dbdacef92049ee100066a23d53217a6e0b7c8b950c9fd3` | `e2ea2528cf781846c2dbdacef92049ee100066a23d53217a6e0b7c8b950c9fd3` | yes |

- Event statuses after the runs (GET /events, 401 events): identical to before; sha256 71d81f4ff31645bfaae1af985e0954a7ec442a44a017c71878046f00f4bf79cf; /health {'api': 'ok', 'database': 'ok', 'events': 401}.
- Archive checks: v1.4 7/7, v1.6 7/7, v1.7 7/7 OK.
- git: modified tracked files (all with mtime before the Phase 0 log: yes): .gitignore, requirements-event-service.txt, scripts/build_events_from_real_run.py, scripts/check_events_in_database.py, src/event_service/api.py, tests/test_event_mapping.py. The assistant code, prompts and results/assistant are untracked (`??`): prompts/, results/assistant/, scripts/run_assistant_dev.py, src/assistant/, tests/test_assistant_graph.py. Nothing staged, nothing committed.
- Files in src/, scripts/, tests/, prompts/ changed after the Phase 0 log: src/assistant/graph.py, src/assistant/report.py, scripts/run_assistant_dev.py, tests/test_assistant_graph.py, prompts/assistant_system_v1_8.txt.
- Files listed above that do not exist: none
- Ollama models: `/api/tags` lists 10 models; all have modified_at 2026-12-04 to 2026-12-09 (before this session); `qwen3:4b` and `qwen3:4b-instruct-2507-q4_K_M` keep the Phase 0 digests (`run_log_v1_8_shutdown.txt`).
- Re-runs, with the first logs kept: `run_log_dev_v1_8_thinking_outputs.txt` shows make_qa.py and export18.py failing (the run folder was given as a path; the scripts take the folder name; they wrote nothing) and the rating CSV being written; `run_log_dev_v1_8_thinking_outputs_2.txt` is the re-run of the two scripts. In `run_log_v1_8_final_checks.txt` the bash-based checks returned empty (Python resolved `bash` to WSL `System32\bash.exe`); `run_log_v1_8_final_checks_2.txt` re-ran them with Git Bash and its values are the ones in this section.
- Heading wording differs between the two v1.8 questions-and-answers files ("Dev run v1.8 INSTRUCT (v1.8 code)" vs "v1.8 THINKING"): a label argument difference only; the content checks are the same.

