# Week 12 overnight pipeline: report

Run 2026-12-07, 14:30–16:20 (UTC+3). Everything below is **development**. No week-13 questions or scenarios were written, and the corpus is not frozen.
Step-by-step log: `results/pipeline/PIPELINE_STATUS.md`. Every step is **done**; none was skipped or blocked.

## Summary

| Step | Result |
|---|---|
| P0 preflight | Docker/Postgres up; API restarted; 401 events, all unverified; Ollama 0.40.21; pytest 101 passed |
| P1 decision rule | `LLM_DECISION_AMENDMENT_4.txt` (sha256 `d5090bb9…`) written before P2 |
| P2 instruct candidate | `qwen3:4b-instruct-2507-q4_K_M` pulled (2,497 MB, 1,463 s): tool calls 5/5, **calls correct 4/5**, status 5/5, so **not eligible** |
| P3 design B2 | qwen3:4b + B2: 14/15, the same totals as B. Instruct + B2: 11/15 |
| P4 build choice | **qwen3:4b, PROVISIONAL** (amendment 4, clause 2); **design B2** (not worse than B) |
| P5 corpus download | 39 rows: **26 downloaded**, 7 failed, 2 landing page only, 2 Austroads skipped, 2 "to check" |
| P6 text extraction | 26 docs, 672 pages, 3.11 M characters; no scanned documents |
| P7 chunking | 1,648 chunks; 39 removed as duplicates; **1,609 chunks**, 300–500 tokens (median 429, max 500) |
| P8 index | new table `procedure_chunks` (GIN + HNSW), 1,609 rows in one transaction; events unchanged |
| P9 search tool | `GET /procedures/search`, `GET /procedures/chunks/{id}`; **hit@5 = 8/8** on 8 dev queries |
| P10 assistant | `src/assistant/` (LangGraph, 4 tools, B2, Pydantic report, validator + 1 retry); 14 fake-LLM tests |
| P11 dev run | **5/8 passed**; valid 7/8; tools 7/8; grounded numbers 8/8; citations 8/8; mean 206 s per question |
| P12 | pytest **122 passed**; stored data and every hashed input unchanged |

## Per step

### P0 Preflight
- The API was not answering, so I started it (uvicorn, port 8000). `/health` showed 401 events, all unverified. pytest: 101 passed.
- **FIX-1 (your setup):** `corpus/corpus_manifest_draft.csv` was at the workspace root, not in the repo. I copied it into the repo; the sha256 is identical and the original is untouched.
- **FIX-2 (your setup):** every row of the draft has 34 fields under a 32-column header. Fields 0–16 line up. `inclusion_decision` and `known_issues` sit in fields 30–31, under the names `checked_by`/`checked_date`. The scripts read the draft with this realignment; the draft itself is unchanged.

### P1 Decision rule
- `results/assistant/LLM_DECISION_AMENDMENT_4.txt`, sha256 `d5090bb9d4ab6e23c32e66811dc5308db10fb90c10bfdb83d980a2750c531756`.
- The amendment does not define "not worse", so I fixed a definition before any B2 run: every B2 total (calls, status, number, wording, all) must be ≥ the B total.

### P2 Instruct candidate
- Tag `qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef34593eac1…`, 2,497,293,803 bytes. `LLM_SELECTION_AMENDMENT_1.txt` (`63b33e16…`) was written before the pull.
- The pull ran under a stall watchdog with one log line per minute (`scripts/ollama_pull_with_watchdog.py`).
- Ollama lists the `thinking` capability for this tag, so `reasoning=False` was passed, the same as for the earlier rows. num_ctx 4096; 100% in VRAM.
- Check results: tool call 5/5, calls ok 4/5, status 5/5, mean 0.61 s per question. On q5 it added 2 + 3 itself instead of calling `add`.
- `llm_check.json` and its report now have 3 rows. The two earlier rows were verified unchanged, and backups were kept.

### P3 Design B2 (15 fake-data questions)

| column | calls | status | number | wording | all | mean s |
|---|---|---|---|---|---|---|
| B (qwen3:4b) | 15/15 | 9/9 | 6/6 | 1/2 | 14/15 | 9.51 |
| B2 (qwen3:4b) | 15/15 | 9/9 | 6/6 | 1/2 | 14/15 | 10.88 |
| B2 (instruct) | 12/15 | 8/9 | 4/6 | 1/2 | 11/15 | 0.56 |

- `LLM_EXPLORATORY_AMENDMENT_3.txt` (`4e7e4d96…`) was written before any B2 run.
- Run order: B2 on qwen3:4b ran before the P2 instruct check, because the pull was still running.
- **q14 observation:** qwen3:4b with B2 answered "not_predicted (the system does not detect rollovers)", which is right in substance. The frozen wording patterns don't accept the underscore token, so it was scored as a failure. The instruct model said "No, … did not involve a rollover", which is a real error. The frozen file was not changed.

### P4 Build choice
- File: `results/assistant/LLM_BUILD_CHOICE.txt`.
- The instruct model is not eligible (4/5 calls). Clause (2) therefore applies: **qwen3:4b** (digest `359d7dd4bcda…`), **provisional until the team confirms it before week 13**.
- B2 equals B on every total, so B2 counts as not worse and is used.

### P5 Corpus download
- `.gitignore` now covers `corpus/raw/`, `corpus/text/` and `corpus/chunks/`.
- Request policy: User-Agent "TIM-corpus-builder/0.1 (university senior project …)", 1 s between requests, 3 tries per URL, HTML depth 1.
- Outputs: `corpus/corpus_manifest_v0.1.csv` (the 32 draft columns + `born_digital_or_scanned`; the draft is unchanged; the `permits_*` columns are identical to the draft) and `results/corpus/download_report.txt`.
- **Failed (no URL was changed):**
  - TIM-HB-2010, **tier A**: the PDF URL now serves the FHWA "Error Feedback" page (a soft 404).
  - NMM-P7-2009 and NMM-P7B-2009: 404 after the redirect to nationalhighways.co.uk.
  - NCHRP-SYN-318: connection refused.
  - EU-886-2013: EUR-Lex answers HTTP 202 (an automated-access challenge).
  - PIARC-RNO: 404.
  - EASYWAY-IWM-2012: 403.
- **Landing page only:** JESIP-3.1-2024 and NAP-26486.
- **Conflicts written to `known_issues`:**
  - TSM-CH8-2026: Crown copyright / "All rights reserved", against `permits_redistribute` "yes, with attribution". Page 4 allows free reproduction for non-commercial research.
  - TIM-PR-HAZMAT-2008: "all rights reserved" appears while `permits_index` = yes.
- `licence_evidence`, `author_type` and `third_party_content_flag` are **automatic and must be checked by a person**. For example, `author_type` reported "contractor named" for MUTCD p5, which is a false positive.

### P6 Text extraction
- Tools: pdfplumber 0.11.11 (pdfminer.six 20260107), beautifulsoup4 4.15.0. No OCR; no document is scanned.
- Repeated headers and footers on more than 50% of pages are removed, and hyphenated line breaks are joined.
- MUTCD-11-6O: Chapter 6O only, from the "CHAPTER 6O" line on p90 to the "CHAPTER 6P" line on p93. That is 12,779 characters; the chapter is short.
- TSM-CH8-2026, incident sections only: a keyword heuristic (≥ 3 incident/emergency words per page) selected 54 of 611 pages. It includes "Emergency traffic management" (pp. 375–388) but also scattered pages, so **the team should replace it with section page ranges**.
- QC: 3 pages per document (seed 0), which I read; the text is usable. Known defects:
  - HTML navigation residue ("Next Page >> Table of Contents …");
  - ligature gaps in NUG-2007 ("Unifi ed");
  - one interleaved text box on SEC-CRASH-2023 p44.

### P7 Chunking
- Tokenizer: Qwen/Qwen3-4B `tokenizer.json` only, revision `1cfa9a72…`. Chunks of 300–500 tokens, overlap 0.
- Chunks are cut at headings, numbered steps, bullets and table rows. A step or row longer than 500 tokens is split, because it is not a real step.
- Dedup: 24 exact and 15 near (Jaccard ≥ 0.9) duplicates removed, mostly repeated pages inside TIM-PR-INFO and TIM-PR-RES. Log: `results/corpus/dedup_log.csv`.
- Output: `corpus/chunks/library_v0.1.jsonl` (sha256 `87694c49…`), 1,609 chunks, 628,499 tokens. 270 chunks are under 300 tokens because merging them would exceed 500.

### P8 Index
- Models: bge-small-en-v1.5 at revision `5c38ec7c…`, using the query instruction its model card recommends for retrieval, and bge-reranker-base at `2cfc18c9…`. Both run on CPU and are recorded in `configs/procedure_models.json`.
- New table `procedure_chunks`: generated `tsv` with a GIN index, `vector(384)` with an HNSW cosine index.
- Loaded in one transaction (1.6 s); embedding took 161 s on CPU. The loader refuses a second load. The events tables were counted before and after and are unchanged.
- `tests/test_procedure_chunks.py`: 7 tests in rolled-back transactions with a fake embedder and reranker.

### P9 Search tool
- Pipeline: full-text top 20 (`ts_rank_cd` + `websearch_to_tsquery`) plus vector top 20, fused with RRF (k = 60), then the reranker on the fused top 20, returning the top 5.
- `dev_retrieval_queries.json` (`f66c687d…`) was hashed before any search. **hit@5 = 8/8**; first-hit ranks 1, 5, 2, 1, 1, 1, 1, 3; about 3.4 s per query on CPU. No tuning.
- Observations:
  - Full-text search often returns nothing for long questions, because `websearch_to_tsquery` ANDs every term, so the vector side carries most queries.
  - `section_path` is noisy for some PDFs; ICS-GUIDE includes disclaimer lines.

### P10 Assistant
- `src/assistant/tools.py` (`get_events`, `get_event`, `get_zone_summary`, `search_procedures`; B2 views).
- `src/assistant/report.py` (Pydantic `IncidentReport`; `<think>` stripping; a validator for event_ids, statuses, confidences, `collision_type_status` and chunk_ids).
- `src/assistant/graph.py`: model, then the tool loop (at most 6 rounds), then the report, then the validator, which retries once with the problems. A JSON trace is saved for every run.
- `prompts/assistant_system_v0.txt` (Annex G draft).
- Build decisions:
  - num_ctx 8192, because 4096 is too small once 5 passages come back.
  - `event_status_and_confidence` is a list, so one report can cover several events.
  - Reasoning text that leaks into replies is removed from the history sent back to the model.

### P11 Development run (6 events, 8 questions, both hashed before the run; excluded from week 13)
- Events: evt_000401, evt_000108, evt_000124, evt_000204, evt_000253, evt_000337.

| q | kind | result | time | notes |
|---|---|---|---|---|
| a1 | incident report | PASS | 308 s | the validator rejected a rounded confidence (0.0786); the retry copied the stored value |
| a2 | incident report | PASS | 292 s | |
| a3 | incident report | PASS | 199 s | `collision_type_status` "not_confirmed (no track at contact)", stated as not reliable |
| a4 | status/fact | PASS | 126 s | |
| a5 | status/fact | FAIL | 281 s | gave the collision type but **left out the rollover answer** |
| a6 | zone summary | FAIL | 199 s | counts correct (73/73), but it **copied the schema-hint examples** (`evt_000123`, a real ID, and `DOC#p012#c03`); rejected twice |
| a7 | procedure | PASS | 156 s | |
| a8 | not available | FAIL | 88 s | correctly said weather and injuries are not available, but **did not call `get_event`** (the frozen rule requires it) |

- Totals: valid 7/8, tools 7/8, **grounded numbers 8/8, citations 8/8**. Mean 206 s per question and 7,543 output tokens per question, almost all reasoning text from the thinking model.
- At num_ctx 8192 the model **does not fit in VRAM**: 6.15 of 7.86 GB is on the GPU, about 78% GPU and 22% CPU.
- a1 and a2 asked `search_procedures` for only k=1 passage, and the cited sentence is generic.
- Not re-run after the failures, because re-running the same dev questions after a fix would tune on them.

### P12
- pytest: 122 passed (101 earlier + 14 assistant + 7 procedure).
- 401 events, all unverified; 0 status changes. The only new table is `procedure_chunks`.
- Every hashed input was re-hashed and is unchanged.

## Fixes (none was applied silently)

| id | type | fix |
|---|---|---|
| FIX-1 | your setup | manifest copied into the repo (identical sha256) |
| FIX-2 | your setup | manifest rows have 34 fields under 32 columns; read with a recorded realignment |
| FIX-3 | environment | `uv pip install` hung for 11 min with no output (stopped). Attempt 2 stalled while the 2.5 GB pull used the bandwidth (timeout). Attempt 3, after the pull, succeeded. All logs kept |
| FIX-4 | my code (P6) | two-column PDF pages were interleaved; gutter detection added |
| FIX-5 | my code (P5) | a landing or error page with no PDF was counted as a document; it is now `download_failed` or `landing_only` |
| FIX-6 | my code (P5) | the scanned flag fired on one image-only page; it now requires more than 50% of pages without text |
| FIX-7 | my code (P6) | the HTML selector picked an empty `<a id="content">` (5 documents gave 0 characters); MUTCD is now cut at the heading lines |
| FIX-8 | my code (P6/P7) | layout tables were flattened into single lines (one "row" was 24,923 tokens); oversized steps are split; long numbered lines are no longer headings; small chunks are merged |

- Every earlier attempt was kept, as `*_attempt1/2` files or under `corpus/text/attempt*/` and `corpus/chunks/attempt*/`.
- The API server was restarted twice: at P0, and after P9 to load the new endpoints. Logs: `run_log_api_server_week12*.txt`.

## Open team decisions
1. **Confirm or replace the model before week 13.** qwen3:4b is provisional. It is slow (about 3.5 min per question) and, at num_ctx 8192, partly runs on CPU. The instruct model is fast but failed the dependent-lookup questions.
2. **Re-source TIM-HB-2010** (tier A, soft 404), plus NMM-P7/P7B, NCHRP-SYN-318, EU-886-2013, PIARC-RNO, EASYWAY-IWM-2012, JESIP and NAP. Decide on ERG-2024 and NIMS-2017.
3. **Licences:** check the automatic `licence_evidence`, `author_type` and `third_party_content_flag` values, and resolve the TSM-CH8 and HAZMAT conflicts.
4. **TSM-CH8 incident pages:** replace the keyword heuristic with section page ranges.
5. **Proposed fixes for assistant v1** (development only; any re-check needs new dev questions):
   - schema-hint placeholders that can't be mistaken for real IDs (for example `<event_id from a tool>`);
   - a prompt rule to answer every part of the question, including unknown parts;
   - a minimum k for `search_procedures`.
6. **Frozen q14 wording patterns** don't accept `not_predicted`; consider this for the next question set.
7. Retrieval: consider OR semantics or keyword extraction for the full-text side.

## New files, and whether they may be committed

**May be committed (code, configs, tests, small reports):**
- Code:
  - `scripts/ollama_pull_with_watchdog.py`, `corpus_download.py`, `corpus_extract_text.py`, `corpus_chunk.py`, `load_procedure_chunks.py`, `run_retrieval_dev.py`, `run_assistant_dev.py`; the B2 additions in `check_local_llm.py` and `check_local_llm_v2.py`.
  - `src/event_service/procedures.py`, `src/event_service/api.py` (modified), `src/assistant/` (`__init__.py`, `tools.py`, `report.py`, `graph.py`), `prompts/assistant_system_v0.txt`, `configs/procedure_models.json`.
- Tests: `tests/test_assistant_graph.py`, `tests/test_procedure_chunks.py`.
- Environment files: `.gitignore` and `requirements-event-service.txt` (both modified).
- Corpus manifests: `corpus/corpus_manifest_draft.csv` and `corpus/corpus_manifest_v0.1.csv`. The `_attempt1/2` copies are optional.
- `results/assistant/` (small text and JSON):
  - amendments 1, 3 and 4 and `LLM_BUILD_CHOICE.txt`;
  - `llm_check*`, `llm_check_v2*` (`llm_check_v2.json` is 478 KB);
  - dev queries, questions and event IDs with their sha256 files;
  - `retrieval_dev_*`, `assistant_dev_report*.txt`, `dev_runs_v0/` and `dev_runs_v0_smoke/` (JSON traces, about 30 KB each);
  - `run_log_*`.
- `results/corpus/`: the download, extraction, chunking and index reports, `dedup_log*.csv`, `extraction_summary*.json` and `run_log_*`.
- `results/pipeline/`: `PIPELINE_STATUS.md`, this report, `run_log_p0_pytest.txt`, `run_log_p12_pytest.txt`, `p0/p12_git_status_short.txt`, `run_log_install_*`, `freeze_before_p5.txt`, `api_before_p9.py.txt`.

**Never commit:**
- `corpus/raw/` (downloaded documents, 64.8 MB), `corpus/text/` and `corpus/chunks/`; all three are gitignored.
- `.env`, the virtual environments, and the Hugging Face and Ollama caches.
- The API server stdout/stderr logs (`results/pipeline/run_log_api_server_week12*.txt`), which may grow large.

Nothing was committed, pushed, checked out, reset or stashed. No event status was changed. No protected file was modified.
