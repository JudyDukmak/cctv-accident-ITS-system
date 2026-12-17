# Week 12 overnight pipeline: status

Resume rule: continue from the first step below that is not `done`, `skipped` or `blocked`.
Started 2026-12-07 (local time UTC+3). All work is development; no week-13 evaluation material is written.

| step | state | outputs |
|---|---|---|
| P0 preflight | done | results/pipeline/run_log_p0_pytest.txt, p0_git_status_short.txt, run_log_api_server_week12*.txt |
| P1 decision rule | done | results/assistant/LLM_DECISION_AMENDMENT_4.txt |
| P2 instruct candidate | done | LLM_SELECTION_AMENDMENT_1.txt, llm_check.json/_report.txt (3 rows), run_log_ollama_pull_instruct.txt, run_log_check_local_llm_instruct.txt |
| P3 design B2 | done | LLM_EXPLORATORY_AMENDMENT_3.txt, llm_check_v2.json/_report.txt (A, B, B2, B2-instruct), run_log_check_local_llm_v2_B2_*.txt |
| P4 apply decision | done | results/assistant/LLM_BUILD_CHOICE.txt (qwen3:4b provisional, design B2) |
| P5 corpus download | done | corpus/corpus_manifest_v0.1.csv, results/corpus/download_report.txt, corpus/raw/ (gitignored), run_log_corpus_download*.txt |
| P6 text extraction | done | corpus/text/<doc_id>.jsonl (gitignored), results/corpus/extraction_report.txt, extraction_summary.json |
| P7 chunking | done | corpus/chunks/library_v0.1.jsonl (gitignored; sha256 87694c49...), results/corpus/chunking_report.txt, dedup_log.csv |
| P8 index | done | table procedure_chunks (1,609 rows), results/corpus/index_report.txt, configs/procedure_models.json, tests/test_procedure_chunks.py |
| P9 search tool | done | GET /procedures/search, GET /procedures/chunks/{id}; results/assistant/retrieval_dev_report.txt (hit@5 8/8) |
| P10 assistant | done | src/assistant/, prompts/assistant_system_v0.txt, tests/test_assistant_graph.py |
| P11 dev run | done | results/assistant/assistant_dev_report.txt, dev_runs_v0/ (8 traces + summary.json), run_log_assistant_dev_v0.txt |
| P12 final report | done | results/pipeline/WEEK12_PIPELINE_REPORT.md, run_log_p12_pytest.txt (122 passed), p12_git_status_short.txt |

## P0 preflight: done
- Docker engine 29.10.1 running; container accident-events-postgres Up.
- FastAPI was not answering: started `.venv-event-service\Scripts\python.exe -m uvicorn src.event_service.api:app --port 8000`
  in the background (pid 23940; logs results/pipeline/run_log_api_server_week12.txt / _err.txt).
  GET /health -> {"api":"ok","database":"ok","events":401}; GET /events?status=unverified&limit=500 -> 401 events (all unverified).
- Ollama 0.40.21 answering; GPU RTX 5060 Laptop 8151 MiB, 0 MiB used, 7899 MiB free.
- git status --short: 135 lines (recorded in results/pipeline/p0_git_status_short.txt; 118 untracked lines under results/).
- pytest: `101 passed in 1.73s` (results/pipeline/run_log_p0_pytest.txt).
- Problems found and fixes (setup):
  - FIX-1 corpus manifest location: `corpus/corpus_manifest_draft.csv` was not in the repo; it is at the workspace root
    `Senior 2/corpus/corpus_manifest_draft.csv`. Copied (not moved) into the repo `corpus/`; sha256 of both
    df26fa7517516a4f598003eb54b026a3c6bd624ca3f6170c577d1238fef8221a (identical). The original is untouched.
  - FIX-2 corpus manifest columns: the header has 32 columns but every one of the 39 data rows has 34 fields. Fields 0-16
    (doc_id .. permits_redistribute) align; the empty block has 13 fields where the header has 11, so the values of
    inclusion_decision and known_issues sit at positions 30-31 (under the header names checked_by / checked_date).
    All other positions are empty in every row. The draft is left unchanged; it is read with this realignment
    (fields 0-16 -> columns 0-16, field 30 -> inclusion_decision, field 31 -> known_issues), and
    corpus_manifest_v0.1.csv is written with the 32 header columns.
  - Note: ERG-2024 has no source_url (known_issues "URL not verified"; it is a "to check" row).

## P1 decision rule: done
- results/assistant/LLM_DECISION_AMENDMENT_4.txt written 2026-12-07T14:36:57+03:00, before P2:
  sha256 d5090bb9d4ab6e23c32e66811dc5308db10fb90c10bfdb83d980a2750c531756
- Interpretation of "not worse than B", fixed here BEFORE any B2 run (the amendment does not define it): with qwen3:4b
  on the 15 questions, B2 is not worse than B if each B2 total (calls, status, number, wording, all) >= the B total.

## P2 instruct candidate: done
- Tag: qwen3:4b-instruct-2507-q4_K_M (= alias qwen3:4b-instruct), 'Qwen3 4B Instruct 2507', Q4_K_M, 2,497,293,803 bytes,
  digest 0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0 (checked on the registry and the tags page).
- LLM_SELECTION_AMENDMENT_1.txt written 14:37:52 BEFORE the pull: sha256 63b33e165c6a122f8b43b2608f54588524611fb38aba6fc99c7de9828406e226.
- Pull: scripts/ollama_pull_with_watchdog.py (10-min stall watchdog, one line per minute, no escape codes);
  success, 2497 MB in 1463 s (results/assistant/run_log_ollama_pull_instruct.txt).
- Ollama 0.40.21; Ollama lists capabilities tools, thinking, completion for this tag, so reasoning=False is passed (same
  setting as the earlier rows). num_ctx 4096 (the v1 script setting); GPU/CPU split 100% in VRAM (report column
  "in VRAM"; `ollama ps` after the run is empty because the script unloads the model).
- check_local_llm.py --append --models qwen3:4b-instruct-2507-q4_K_M --think off: tool call 5/5, calls ok 4/5
  (q5: computed 2 + 3 itself, no add call), status 5/5; load 3.6 s, mean 0.61 s, peak GPU 4959 MiB.
  Earlier two rows verified unchanged; backups llm_check_before_append_2models.json / llm_check_report_before_append_2models.txt.
- Note: v1 number_ok bug (evt_TEST05 counted as 5) is still in the v1 script by design (frozen); it does not affect
  eligibility (calls + status only).

## P3 design B2: done
- LLM_EXPLORATORY_AMENDMENT_3.txt written 14:38:50 BEFORE any B2 run: sha256 4e7e4d965fbe4042c35112ea712a6b585b399a514cad0bb3a86d8d5f1b46f075.
  (The fake data has no type_fallback_reason, so collision_type_status is "observed" for every fake event.)
- B2 implemented in scripts/check_local_llm_v2.py (b2_view, B2 prompt rule, --model/--labels/--append/--amendment).
- Run order: B2 with qwen3:4b ran at 11:40Z, BEFORE the P2 instruct check (the instruct pull was still running);
  B2-instruct ran at 12:07Z after P2. Neither run changed any frozen input (input hashes checked by the script).
- Totals (15 questions)      calls  status number wording all    mean s
  B  qwen3:4b                15/15  9/9    6/6    1/2     14/15  9.51
  B2 qwen3:4b                15/15  9/9    6/6    1/2     14/15  10.88
  B2 instruct                12/15  8/9    4/6    1/2     11/15  0.56
- q14 observation: the B2 qwen3:4b answer is correct in substance ("not_predicted (the system does not detect
  rollovers)", no yes/no) but the frozen accept patterns do not match the underscore token -> scored as a failure.
  The instruct model said "No, ... did not involve a rollover" (a real error). The frozen questions file is unchanged.
- Report header note: the report's "generated ... qwen3:4b digest" line is the original run's header; the per-column
  lines give each column's model and digest.

## P4 apply decision: done
- Instruct candidate not eligible (4/5 calls) -> amendment 4 clause (2): qwen3:4b PROVISIONAL (team confirms before week 13).
- B2 equal to B on every total -> not worse -> design B2. Details: results/assistant/LLM_BUILD_CHOICE.txt.

## P5-P8 environment (done before P5)
- .gitignore: appended corpus/raw/, corpus/text/, corpus/chunks/.
- FIX-3 install hang: `uv pip install pdfplumber beautifulsoup4` (PowerShell background) hung 11 min with no output and
  no network (log run_log_install_p5_pdfplumber_bs4.txt, kept); stopped. Attempt 2 (Git Bash, stdin closed, 300 s
  timeout) resolved but its downloads stalled while the 2.5 GB Ollama pull used the bandwidth (exit 124; log _attempt2).
  Attempt 3 after the pull, with all P5-P8 packages: success in 2m45s, 39 packages added, none upgraded
  (results/pipeline/run_log_install_p5_p8_attempt3.txt). torch 2.15.0+cpu in .venv-event-service only.
  requirements-event-service.txt updated (block appended). pytest after install: 115 passed (101 + 14 new assistant tests).

## Prepared before the corpus/index runs (P8-P11 inputs written BEFORE any search or assistant run)
- configs/procedure_models.json: bge-small-en-v1.5 rev 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a (query instruction
  "Represent this sentence for searching relevant passages: " - the model card recommends it for passage retrieval
  queries, never for passages); bge-reranker-base rev 2cfc18c9415c912f9d8155881c133215df768a70; Qwen/Qwen3-4B
  tokenizer.json rev 1cfa9a7208912126459214e8b04321603b3df60c (chunking).
- results/assistant/dev_retrieval_queries.json sha256 f66c687dc2dd2eed237fffae98de0f767c4ec016a1e8027b9d6363d5b8e897ea
  (15:10:30, before any search; relevance rules from manifest topics only).
- results/assistant/dev_event_ids.json sha256 2417f1257d4aeb112be784cf045fa48177431ac603c45aaf9227658d362a7245:
  evt_000401 + numpy default_rng(0) 5 of 1..400 -> evt_000108, evt_000124, evt_000204, evt_000253, evt_000337
  (EXCLUDED from week 13).
- results/assistant/dev_questions_assistant_v0.json sha256 9414f57d3e73cff46b862601389b533465580ba56487389012a9e0464172dda2
  (15:11:28, before any assistant run): 3 incident reports, 2 status/fact, 1 zone summary, 1 procedure, 1 not-available.
- Code written: scripts/corpus_extract_text.py (P6), scripts/corpus_chunk.py (P7), src/event_service/procedures.py +
  scripts/load_procedure_chunks.py (P8), API GET /procedures/search and GET /procedures/chunks/{chunk_id} (P9; copy of
  the previous api.py in results/pipeline/api_before_p9.py.txt), scripts/run_retrieval_dev.py (P9),
  src/assistant/{tools,report,graph}.py + prompts/assistant_system_v0.txt (P10), scripts/run_assistant_dev.py (P11),
  tests/test_assistant_graph.py (14 tests, fake LLM), tests/test_procedure_chunks.py (7 tests, rolled back).
- FIX-4 (own code, P6): pdfplumber interleaved the two columns of two-column PDF pages (seen on VIDEO-SHARE-2021 p2).
  Added gutter detection (corpus_extract_text.gutter_x): such pages are read left column, then right column.
- FIX-5 (own code, P5): a row whose PDF URL answered an HTML page without a downloadable PDF was recorded as
  landing_only and would have been treated as a downloaded document (TIM-HB-2010's URL now answers the "FHWA
  Operations Error Feedback" page = soft 404). Fixed: error page -> download_failed; other landing pages ->
  landing_only, not a document (no sha256, not extracted). The manifest is rebuilt from the saved download.json files
  (no new downloads); the first manifest/report are kept as *_attempt1.

## P5 corpus download: done (3 runs of the manifest builder; ONE download pass)
- Run 1 (15:07-15:14, downloads + manifest) -> corpus_manifest_v0.1_attempt1.csv / download_report_attempt1.txt (kept).
  Run 2 (FIX-5) and run 3 (FIX-6) only rebuilt the manifest from corpus/raw/*/download.json (no new requests).
- FIX-6 (own code): the scanned flag was set when ANY page without a text layer had an image (a cover page made
  ICS-GUIDE-2006 and WHO-GP-2021 "scanned"); now scanned = > 50% of pages without a text layer (same rule as P6), and
  born_digital_or_scanned lists the count of such pages. Licence sentences are now one line each.
- Result: 39 rows -> downloaded 26 (12 PDF, 14 HTML publications); download_failed 7; landing page only 2; skipped 2
  (Austroads: AGTM09-2020, AUS-M63); not downloaded ("to check") 2 (ERG-2024, NIMS-2017; no verified URL).
  download_failed: TIM-HB-2010 (the PDF URL answers the FHWA "Error Feedback" page = soft 404), NMM-P7-2009 and
  NMM-P7B-2009 (404 after the redirect to nationalhighways.co.uk), NCHRP-SYN-318 (connection refused),
  EU-886-2013 (EUR-Lex answers HTTP 202 = automated-access challenge), PIARC-RNO (404), EASYWAY-IWM-2012 (403).
  landing_only (not used): JESIP-3.1-2024 (79 PDF-like links tried, none a PDF), NAP-26486 (no PDF link).
  No source_url was changed (team decision; TIM-HB-2010 is tier A and should be re-sourced).
- HTML publications: the HTML pages were used; their PDF versions were recorded in known_issues, not downloaded.
- corpus_manifest_draft.csv unchanged (sha256 df26fa75...); permits_* columns identical to the draft (checked).
- Conflicts written to known_issues (permits_* unchanged): TSM-CH8-2026 (Crown copyright / "all rights reserved"
  text vs permits_redistribute "yes, with attribution"; p4 says reproduction free of charge for non-commercial
  research), TIM-PR-HAZMAT-2008 ("all rights reserved" found while permits_index = yes; probably third-party material).
- Caveat: licence_evidence, author_type ("contractor named" = the report documentation page has a "Performing
  Organization" field; one false positive on MUTCD p5) and third_party_content_flag (16 documents with credit lines)
  are automatic and must be checked by a person.

## P6 text extraction: done (2 runs)
- pdfplumber 0.11.11 (pdfminer.six 20260107), beautifulsoup4 4.15.0; no OCR; no document flagged scanned.
- Run 1 -> kept as corpus/text/attempt1/ (gitignored) and results/corpus/extraction_*_attempt1.*.
- FIX-7a (own code): 5 HTML publications gave 0 characters (TIM-BP-2010, TIM-PM-WEB, CAD-TMC-2020, SSP-HB-2008,
  TIM-FSI-2010): the main-content selector picked FHWA's EMPTY skip-link anchor <a id="content">. Now a container is
  used only if it holds >= 30% of the body text, else <body>.
- FIX-7b (own code): MUTCD Chapter 6O is cut at the heading lines (from 'CHAPTER 6O' p90 to 'CHAPTER 6P' p93), not at
  page borders (run 1 kept the end of 6N on p90). Chapter 6O = pp. 90-93, 12,779 characters (the chapter is short).
- Run 2: 26 documents, 672 pages, 3,222,151 characters.
- TSM-CH8-2026 rule (incident sections only): pages with >= 3 matches of incident / emergency / unplanned event /
  police / breakdown / collision words -> 54 of 611 pages (5-6, 8, 24, 26-27, 29-30, 41, 84, 104, 112, 126,
  129-133, 135, 141, 154, 191, 204, 253, 266, 375-386, 388, 405, ...). It contains the 'Emergency traffic management'
  section (pp. 375-388) but also scattered pages: a heuristic; the team should replace it with section page ranges.
- QC (3 pages per document, seed 0; excerpts in extraction_report.txt) - read by me: text is usable. Known defects:
  HTML navigation residue at page starts ("Next Page >> Table of Contents << Previous Page", breadcrumbs),
  ligature spacing in NUG-2007 ("Unifi ed", "Traffi c"), a text-box layout still interleaved on SEC-CRASH-2023 p44,
  "very long word" flags are mostly URLs; MUTCD p93 contributes only its running header (28 characters).

## P7 chunking: done (chunker run 3 times, extraction rerun once)
- Tokenizer Qwen/Qwen3-4B tokenizer.json only, rev 1cfa9a7208912126459214e8b04321603b3df60c (pinned in
  configs/procedure_models.json); 300-500 tokens; overlap 0; chunk_id <doc_id>#p<NNN>#c<NN>.
- Run 1 (kept: corpus/chunks/attempt1/, *_attempt1) had chunks up to 24,923 tokens (96 > 500) and 1-token chunks.
- FIX-8 (own code): (a) P6: old FHWA HTML pages put the whole page in a layout table and every table row was
  flattened into ONE line -> only data-table rows (no block elements, cells <= 400 characters) are flattened; P6 run 3
  (run 2 kept in corpus/text/attempt2/). (b) a step/bullet/table row over 500 tokens (a PDF bullet that swallowed the
  following text, or a layout row) is split like a paragraph (sentence ends, then lines/words); (c) a numbered line
  over 60 characters is a numbered paragraph, not a heading; (d) chunks < 300 tokens are merged with the next (else
  previous) chunk of the same document when the result is <= 500 tokens. Units now carry their end page (page_end).
- Run 2 = run 3 (run 3 only corrected a sentence in the report; the library is byte-identical, sha256
  87694c49cad314221be6968febf7d9565bd9519c132ed9843209abc3848af5d1).
- Result: 1,648 chunks -> dedup removed 24 exact + 15 near (mostly repeated pages inside TIM-PR-INFO-2008 and
  TIM-PR-RES-2008) -> 1,609 chunks, 628,499 tokens; per chunk min 8, median 429, max 500; 270 chunks < 300 tokens
  (merging would exceed 500, or very short documents).
- timeline_stage = the document's timeline_stages from the manifest (document level).

## P8 index: done
- New table procedure_chunks only (own MetaData; GIN index on the generated tsv, HNSW vector_cosine_ops on
  embedding(384), doc_id index). Loaded 1,609 rows in ONE transaction (1.6 s); embedding 161 s on CPU; 0 empty
  tsvectors; events tables before/after (401 events, 0 status changes, 401 unverified) unchanged.
  The script refuses to load into a non-empty table. Report results/corpus/index_report.txt.
- Packages in .venv-event-service only (see P5-P8 environment); requirements-event-service.txt updated.
- tests/test_procedure_chunks.py (7 tests; rolled-back transactions; fake embedder/reranker; events counts checked):
  full suite 122 passed.

## P9 search tool: done
- API: GET /procedures/search?q=...&k=5 (k 1..20; 503 if the table is missing) and GET /procedures/chunks/{chunk_id}
  ('#' URL-encoded as %23; used by the assistant's validator). Read-only.
- API server restarted to load the new endpoints (old pids 23940/10220 stopped; new logs
  results/pipeline/run_log_api_server_week12_p9*.txt); /health 401 events.
- dev_retrieval_queries.json hashed before any search (f66c687d...). hit@5 = 8/8; first-hit ranks 1,5,2,1,1,1,1,3;
  warm latency mean 3.36 s (CPU reranker on 20 passages). No tuning.
- Observations (not tuned): FTS often returns nothing for long natural-language questions (websearch_to_tsquery ANDs
  all terms), so the vector list carries most queries; relevant_doc_ids were conservative (r2: SSP-HB/SSP-FOG chunks
  on advance warning ranked above the MUTCD/TSM ones); section_path is noisy for some PDFs (ICS-GUIDE: disclaimer and
  'CHAPTER' lines detected as headings).

## P10 assistant: done (code + fake-LLM tests)
- src/assistant/tools.py (get_events, get_event, get_zone_summary, search_procedures; design B2 views),
  report.py (Pydantic IncidentReport: observed_facts, event_status_and_confidence (a LIST, one entry per event),
  applicable_procedure, interpretation, not_available; <think> stripped; validator for event_ids, statuses,
  confidences, collision_type_status, chunk_ids), graph.py (LangGraph model -> tools loop (max 6 rounds) -> report ->
  validation, one retry with the problems; JSON trace). prompts/assistant_system_v0.txt = Annex G draft.
- Build decisions: num_ctx 8192 (4096 too small with 5 passages); leaked reasoning removed from the history passed
  back to the model (the trace keeps the raw reply); event_status_and_confidence is a list so a report can cover
  several events.
- tests/test_assistant_graph.py: 14 tests with a fake LLM and a fake service client, all pass.

## P11 dev run: done
- Inputs hashed before any run (dev_assistant_inputs_sha256.txt); smoke run (a4 only) -> dev_runs_v0_smoke/ (kept).
- qwen3:4b (provisional) + B2, num_ctx 8192: PASSED 5/8 | valid 7/8 | tools 7/8 | grounded numbers 8/8 | cites 8/8 |
  own checks 7/8; latency mean 206 s (max 308 s), output tokens mean 7,543 (reasoning text).
- At num_ctx 8192 the model does not fit in VRAM: ollama ps size 7.86 GB, 6.15 GB in VRAM (~78% GPU / 22% CPU).
- Failures: a5 omitted the rollover entirely (no yes/no, no not_predicted); a6 copied the example values of the JSON
  schema hint (evt_000123 - a REAL event id - and DOC#p012#c03) into its report: rejected twice by the validator (the
  counts 73/73 were correct); a8 answered "not available" correctly but without calling get_event (frozen rule: fail).
- Validator retry worked on a1 (a rounded confidence 0.0786 was rejected; the retry copied the stored value).
- Not re-run after the failures (re-running the same dev questions after a fix would tune on them); fixes proposed.
- Model unloaded afterwards (ollama stop qwen3:4b; GPU 0 MiB).

## P12: done
- pytest 122 passed (results/pipeline/run_log_p12_pytest.txt). Stored data unchanged: 401 events, all unverified,
  0 status changes; tables events, event_status_changes, procedure_chunks (new). All hashed inputs re-hashed: unchanged.
