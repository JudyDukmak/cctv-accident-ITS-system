# Week 12 – Procedure corpus v0.2

## Final state (after TOC removal, 2026-12-10)

| | Value |
|---|---|
| Include documents | 29 (manifest v0.2: 40 rows × 33 values, 11 exclude) |
| Pages extracted | 792 |
| Chunks before / after dedup | 1,817 / 1,786 (22 exact + 9 near removed) |
| Tokens (Qwen3-4B tokenizer, after dedup) | 700,129 |
| Library | `corpus/chunks/library_v0.2.jsonl`, sha256 `f3811ec826510570b6fd2a0021e52d75e6fc0c4cc8c45b69771780cf5800891a` |
| Database `procedure_chunks` | 1,786 rows, `corpus_version` v0.2, 29 doc_ids; events tables unchanged (401, 0, 401) |
| P9 retrieval (8 development queries) | hit@5 = 8/8 |

The sections below record how this state was reached. Sections 1–9 show the counts before TOC removal; section 10
covers the TOC step. All settings are listed in `corpus/CORPUS_PIPELINE_SETTINGS_v0.2.md`.

---

Date: 2026-12-09/10. Development corpus. It is not frozen, and it is used only for the incident-report assistant.
No model was trained, and no test data was used.

## 1. What changed from v0.1 to v0.2

| | v0.1 | v0.2 |
|---|---|---|
| Manifest | `corpus/corpus_manifest_v0.1.csv` (unchanged on disk, no longer used) | `corpus/corpus_manifest_v0.2.csv`: 40 rows × 33 values; 29 `include`, 11 `exclude` |
| Documents in the library | 26 | 29 (new: TIM-HB-2010, EU-886-2013, EUEIP-RH-2021; PDFs placed manually) |
| Pages extracted | 672 | 793 |
| Chunks before / after dedup | 1,648 / 1,609 | 1,827 / **1,796** |
| Tokens (Qwen3-4B tokenizer, after dedup) | 628,499 | 704,521 |
| Library | `corpus/chunks/library_v0.1.jsonl` | `corpus/chunks/library_v0.2.jsonl`, sha256 `2cbe579e2e93b3201ca7ed0339ffe2f7249fcb49d6c62f50128ea8179a8f6d67` |

The scripts now use v0.2 only: `corpus_extract_text.py`, `corpus_chunk.py` and `load_procedure_chunks.py`. The v0.1
files on disk were not deleted.

**Chunking settings are unchanged:**
- 300–500 tokens per chunk, overlap 0;
- Qwen/Qwen3-4B tokenizer at revision `1cfa9a72…`;
- dedup by exact sha256, then 5-word shingle Jaccard ≥ 0.9, keeping the higher tier, then the newer year.

**Extraction changes in v0.2.** Each rule was added after an issue was found in an earlier attempt. All attempts are kept
under `corpus/chunks/v0.2_attempt1..5/`, `corpus/text/v0.2/attempt1..5/` and `results/corpus/v02/attempt*/`.

- **Page selection read from the manifest:**
  - EUEIP-RH-2021: pp. 218–229 only;
  - USFA-FA323: Appendices B and C removed (cut at the last "Appendix B" line);
  - MUTCD-11-6O: Chapter 6O only;
  - TSM-CH8-2026: keyword-selected incident pages (unchanged rule).
- **HTML pages:**
  - only the main content container is read (`content`, `contenttext` or `contentdiv`);
  - navigation lines are removed: pager and breadcrumb lines ("Next Page >>", "Home >> Contents >> …"), site menus, and lines that are only "-" or "|";
  - the page title is kept on the first page only;
  - data-table rows become one line, with cells joined by " | ".
- **Both PDF and HTML:**
  - the "Form DOT F 1700.7 … Reproduction of completed page authorized" form tail is removed;
  - a repeated header or footer line (on more than 50% of pages) is removed, except:
    - lines without letters are never removed;
    - structural labels are never removed (Article N, Standard/Guidance/Option/Support, CHAPTER N, Section N.N);
    - PDFs with fewer than 10 pages are skipped.
- **PDF page numbers:** an edge line (first or last 3 lines) that is only a number is removed only if it follows the
  page sequence (printed number = page index + a constant offset), and only in documents where that sequence holds on
  at least 50% of the pages. It was detected in:

  | Document | Offset | Pages where it holds |
  |---|---|---|
  | CEDR-TIM-2011 | 0 | 82/83 |
  | SEC-CRASH-2023 | −12 | 48/58 |
  | TSM-CH8-2026 | −2 | 581/610 |
  | WHO-GP-2021 | 0 | 32/33 |

  All other number-only lines (table values, sign codes, dimensions) are kept.
- **Chunker:** the MUTCD labels "Standard:", "Guidance:", "Option:" and "Support:" always start a new line.

Every removed line, with its rule and count, is listed in `results/corpus/v02/removed_lines_v02.txt`.

## 2. Checks before loading (all passed)

| Check | Result |
|---|---|
| TSM-CH8-2026: no sign code removed; only page numbers on the sequence (offset −2) removed | PASS: 581 page-number lines removed, 0 sign codes |
| No navigation-pattern line left in any chunk | PASS: 0. The 18 remaining lines are real headings ("Table of Contents", "Contents", "Contact Us") |
| TIM-PR-RES-2008 row "Firefighter (3) \| \| Extrication \| 15 \| $35.00 \| Scene protection \| 15" | PASS |
| EU-886-2013 Article 1–11 present | PASS |
| MUTCD-11-6O labels at the start of a line | PASS: Guidance 7, Option 4, Support 8, Standard 0 (the PDF chapter also has 0) |
| WHO-GP-2021 / SEC-CRASH-2023 page numbers removed | PASS: none left at page edges |
| Manifest v0.2: 40 rows × 33 values | PASS |
| Dedup list totals match the CSV log and the chunk counts | PASS: 31 = 22 exact + 9 near = 1,827 − 1,796 |

The check output is in `results/corpus/v02/attempt6_checks_v02.txt`.

## 3. Per document: pages extracted, tokens and chunks, v0.1 → v0.2

| doc_id | pages v0.1 | pages v0.2 | tokens v0.1 | tokens v0.2 | chunks v0.1 | chunks v0.2 |
|---|---|---|---|---|---|---|
| TIM-HB-2010 | – | 108 | – | 60,195 | – | 154 |
| TIM-BP-2010 | 9 | 9 | 70,201 | 70,041 | 176 | 175 |
| TIM-PR-INFO-2008 | 16 | 16 | 22,331 | 24,927 | 55 | 60 |
| TIM-PR-TC-2008 | 12 | 12 | 16,435 | 16,250 | 43 | 43 |
| TIM-PR-HAZMAT-2008 | 12 | 12 | 23,382 | 23,226 | 58 | 57 |
| ICS-GUIDE-2006 | 63 | 63 | 29,476 | 29,484 | 76 | 76 |
| TIM-PM-WEB | 1 | 1 | 658 | 636 | 2 | 2 |
| TIM-PM-2015 | 13 | 13 | 18,833 | 18,823 | 48 | 48 |
| CAD-TMC-2020 | 8 | 8 | 17,749 | 17,736 | 45 | 45 |
| VIDEO-SHARE-2021 | 2 | 2 | 895 | 895 | 3 | 3 |
| MUTCD-11-6O | 4 | 4 | 2,552 | 2,568 | 7 | 7 |
| CEDR-TIM-2011 | 83 | 83 | 33,585 | 33,591 | 86 | 86 |
| SEC-CRASH-2023 | 58 | 58 | 21,872 | 21,857 | 56 | 56 |
| SSP-FOG-2010 | 9 | 9 | 17,427 | 17,392 | 46 | 47 |
| SSP-HB-2008 | 9 | 9 | 61,085 | 61,083 | 152 | 152 |
| QC-LAWS-2009 | 9 | 9 | 34,294 | 34,275 | 91 | 91 |
| TIM-PR-RES-2008 | 12 | 12 | 44,675 | 49,653 | 121 | 128 |
| TIM-INTRO-2022 | 2 | 2 | 1,295 | 1,295 | 4 | 4 |
| EDC6-CAD-2022 | 2 | 2 | 1,105 | 1,105 | 3 | 3 |
| TIM-FSI-2010 | 8 | 8 | 10,910 | 10,898 | 27 | 27 |
| TMC-OPS-HB | 195 | 195 | 81,977 | 81,954 | 215 | 215 |
| FMOH-CH10 | 1 | 1 | 8,884 | 8,851 | 21 | 21 |
| NUG-2007 | 2 | 2 | 1,184 | 1,184 | 4 | 4 |
| USFA-FA323 | 45 | 41 | 24,237 | 22,444 | 60 | 55 |
| TSM-CH8-2026 | 54 | 54 | 42,346 | 42,360 | 112 | 112 |
| EU-886-2013 | – | 5 | – | 4,610 | – | 11 |
| TIM-PR-WZ-2008 | 10 | 10 | 27,845 | 28,061 | 67 | 67 |
| WHO-GP-2021 | 33 | 33 | 13,266 | 13,266 | 31 | 31 |
| EUEIP-RH-2021 | – | 12 | – | 5,861 | – | 16 |
| **Total** | **672** | **793** | **628,499** | **704,521** | **1,609** | **1,796** |

**Notable changes:**
- TIM-PR-RES-2008 gained 7 chunks because its cost tables are now kept as rows. Under v0.1 these values were removed
  as "page numbers".
- USFA-FA323 lost 4 pages and 5 chunks because Appendices B and C were removed, as the manifest says.
- TIM-PR-INFO-2008 gained 5 chunks because the navigation text was removed before dedup.

## 4. Dedup (31 chunks removed)

The full list is in `results/corpus/v02/dedup_removed_v02.txt`. For each removed chunk it gives the removed ID, the
final surviving chunk ID, the similarity, and the first 150 characters of both. The CSV is
`results/corpus/v02/dedup_log_v02.csv`. Its "kept" column is the final survivor; "compared_with" is the chunk the
similarity was measured against.

| Removed from | Kept in | Exact | Near |
|---|---|---|---|
| TIM-PR-INFO-2008 | TIM-PR-INFO-2008 | 14 | 4 |
| TIM-PR-RES-2008 | TIM-PR-RES-2008 | 8 | 2 |
| TIM-PR-INFO-2008, TIM-PR-TC-2008, TIM-PR-WZ-2008 | TIM-PR-HAZMAT-2008 | 0 | 3 |
| **Total** | | **22** | **9** |

The within-document duplicates are FHWA primer pages that repeat the same text on several saved pages. The three
cross-document near duplicates are the shared front matter of the FHWA primer series.

## 5. Database: `procedure_chunks` full reload

- **Command:** `.venv-event-service\Scripts\python.exe scripts\load_procedure_chunks.py`.
- **Logs:** `results/corpus/v02/run_log_load_procedure_chunks_v02.txt` and `index_report_v02.txt`.
- **One transaction (1.9 s):** 1,609 rows deleted (all v0.1 rows) and 1,796 rows inserted, all with
  `corpus_version = 'v0.2'`. Chunks with an empty tsvector: 0.
- **Exclude doc_ids:** none of the 11 were in the table before the reload, so 0 of their rows were deleted, and none
  are in the library.
- **Embedding:** BAAI/bge-small-en-v1.5 at revision `5c38ec7c…`, CPU, normalised; 124.5 s.
- **Reranker:** BAAI/bge-reranker-base at revision `2cfc18c9…`, cached.
- **Indexes kept:**
  - `ix_procedure_chunks_tsv`: GIN on `tsv`;
  - `ix_procedure_chunks_embedding_hnsw`: HNSW, `vector_cosine_ops`;
  - `ix_procedure_chunks_doc_id`;
  - the primary key on `chunk_id`.
- **Events tables before / after:** events 401, status changes 0, unverified 401 → unchanged. No event status was changed.

## 6. Manifest v0.2: pipeline columns (Step 5)

- Only empty cells of these 6 columns were filled: `sha256`, `file_size_bytes`, `pages_total`, `extraction_tool`,
  `n_tokens`, `n_chunks`.
- **90 cells filled:**
  - TIM-HB-2010: `sha256`, `file_size_bytes` and `pages_total`;
  - all 29 include rows: `extraction_tool`, `n_tokens` and `n_chunks`.
- **84 cells were already filled and agree with the computed values; 0 disagree.**
- The manifest still has 40 rows × 33 values.
- Earlier in this step, one explicit edit was made at the user's request, in WHO-GP-2021 `known_issues` (page 36 has only the fragment
  '9, 43, 2').
- **Log and backup:** `results/corpus/v02/manifest_fill_v02.txt`; the pre-step backup is `results/corpus/v02/corpus_manifest_v0.2_before_step5.csv`.

## 7. Retrieval checks against the live API (`GET /procedures/search`)

The search pipeline is unchanged: FTS top 20 + vector top 20 → RRF (k = 60) → bge-reranker-base on the fused top 20 →
top k.

### 7.1 Three sample queries (top 3)

| Query | 1 | 2 | 3 |
|---|---|---|---|
| unprotected accident area information content | EU-886-2013 (#p003#c00, +0.969) | EU-886-2013 (#p003#c01, +0.832) | TSM-CH8-2026 (#p606#c01, index page, +0.065) |
| secondary crash prevention at the queue | SEC-CRASH-2023 (#p003#c00, +0.895) | SEC-CRASH-2023 (#p041#c00, +0.891) | SEC-CRASH-2023 (#p042#c00, +0.880) |
| incident warning and management phases | EUEIP-RH-2021 (#p218#c00, +0.997) | EUEIP-RH-2021 (#p219#c00, +0.993) | EUEIP-RH-2021 (#p221#c00, +0.989) |

For the first and third queries, the new documents (EU-886-2013 and EUEIP-RH-2021) are retrieved first.
The results are in `results/corpus/v02/sample_queries_v02.txt` and `.json`.

### 7.2 The 8 P9 development queries (hit@5), before vs after

The queries file and its frozen hash are unchanged; the script checked the hash. The P9 rule is unchanged, and there
was no tuning.

| id | Query | v0.1: first hit rank | v0.2: first hit rank |
|---|---|---|---|
| r1 | TMC operator verifies an incident with CCTV | 1 | 1 |
| r2 | advance warning signs and taper for a lane closure | 5 | 1 |
| r3 | roadway / incident clearance time definitions | 2 | 2 |
| r4 | secondary crash and its prevention | 1 | 1 |
| r5 | quick clearance laws | 1 | 1 |
| r6 | hazmat spill notification and identification | 1 | 2 |
| r7 | unified command and the incident commander | 1 | 1 |
| r8 | safety service patrol vehicle positioning | 3 | 2 |
| **hit@5** | | **8/8** | **8/8** |

- **Results:** `results/corpus/v02/retrieval_dev_report_v02.txt` and `retrieval_dev_results_v02.json`. The v0.1 results
  in `results/assistant/` are unchanged.
- **Latency:** the mean warm latency was 14.3 s per query in this run, against 3.3 s in the P9 run. The cause was not
  investigated. The pipeline and models are the same, so it is probably the state of the API process or the machine
  (the API had been running since the earlier session). It should be measured again before any latency claim is made.
- The 8-question assistant evaluation was not run, as instructed.

## 8. Known issues

- **TSM page selection:** "TSM-CH8-2026 sign-code pages (e.g. 7001, 7402) are outside the 54 keyword-selected pages; to be fixed when TSM section page ranges are set."
- **Pages without a text layer** (no OCR): TIM-HB-2010 pp. 2, 4, 6, 8, 10, 30, 50, 115; WHO-GP-2021 pp. 1, 2, 35
  (p. 36 has only '9, 43, 2'); also some pages in ICS-GUIDE-2006, SEC-CRASH-2023, TMC-OPS-HB and TSM-CH8-2026 (listed in
  `extraction_report_v02.txt`).
- **Contents-list headings stay in the chunks:**
  - 18 headings remain: "Table of Contents", "Contents" or "Contact Us";
  - entries of a document's own contents list also remain;
  - they are document content, not site navigation.
- **Search latency:** see 7.2.
- **Template bug in the assistant:** not part of this step. It will be fixed separately.

## 9. Reproduce

```
.venv-event-service\Scripts\python.exe scripts\corpus_extract_text.py
.venv-event-service\Scripts\python.exe scripts\corpus_chunk.py
.venv-event-service\Scripts\python.exe scripts\load_procedure_chunks.py
.venv-event-service\Scripts\python.exe scripts\run_retrieval_dev.py --report results\corpus\v02\retrieval_dev_report_v02.txt --results results\corpus\v02\retrieval_dev_results_v02.json
```

The run logs are in `results/corpus/v02/`: `run_log_extract_v02_attempt6.txt`, `run_log_chunk_v02_attempt6.txt`,
`run_log_load_procedure_chunks_v02.txt` and `run_log_retrieval_dev_v02.txt`. None of the scripts overwrite an existing
output.

## 10. TOC removal (added 2026-12-10)

This change was made after sections 1–9 were written. **The counts here replace the library, database and manifest
counts given above.** Sections 1–9 describe the run before TOC removal (attempt 6, kept in
`corpus/chunks/v0.2_attempt6/` and `results/corpus/v02/attempt6/`).

**Rule** (`corpus_extract_text.py`: `TOC_LINE`, `TOC_HEADING`, `TOC_PAGE_SHARE`; PDF and HTML):
- A TOC line is a heading + dot leaders + page number, or a heading + a page number after 2+ spaces or a tab.
- A page is a TOC page only if ≥ 60% of its non-empty lines are TOC lines.
- Only on TOC pages are the TOC lines and the contents heading ("Table of Contents", "Contents", "List of Figures" or "List of Tables") removed.
- Every removed line is logged with its page in `results/corpus/v02/toc_removed_v02.txt`.

| doc_id | TOC pages (PDF) | Lines removed | Chunks before → after |
|---|---|---|---|
| TIM-HB-2010 | 11, 12, 13, 14 | 82 | 154 → 151 |
| ICS-GUIDE-2006 | 5 | 26 | 76 → 74 |
| CEDR-TIM-2011 | 6 | 39 | 86 → 85 |
| SEC-CRASH-2023 | 7, 9 | 56 | 56 → 54 |
| USFA-FA323 | 5, 6 | 52 | 55 → 53 |
| **Total** | 10 pages | **255** | **1,796 → 1,786** |

The other 24 include documents had no page that passed the 60% test. Some contents pages are not detected because
their lines have neither dot leaders nor a 2+ space gap. TSM-CH8-2026 is an example ("4.1 General 41"), but its
contents pages are not among the selected pages anyway.

**Checks: all passed** (`results/corpus/v02/attempt7_checks_v02.txt`):
- All previous checks still pass.
- Every page outside the detected TOC pages is byte-identical to attempt 6, so no TOC-like line was removed elsewhere.
- Every logged TOC line is on a detected TOC page.
- The manifest still has 40 rows × 33 values.
- Dedup: 31 = 22 exact + 9 near = 1,817 − 1,786.

**Chunk changes:** chunk IDs removed, added and with new text are listed in `results/corpus/v02/toc_chunk_changes_v02.json`.

**Database (full reload):**
- library `corpus/chunks/library_v0.2.jsonl`, sha256 `f3811ec826510570b6fd2a0021e52d75e6fc0c4cc8c45b69771780cf5800891a`;
- one transaction (1.5 s): 1,796 rows deleted, 1,786 inserted; corpus_version `v0.2`; empty tsvectors 0;
- events tables unchanged (401, 0, 401); the GIN and HNSW indexes are in place;
- log: `results/corpus/v02/run_log_load_procedure_chunks_v02_toc.txt`.

**Manifest v0.2:** only `n_tokens` and `n_chunks` were updated, for the 5 documents above (10 cells; full list in
`results/corpus/v02/manifest_update_toc_v02.txt`).

**Retrieval:**
- **P9: hit@5 = 8/8, with the same first-hit ranks as the attempt-6 run** (r1 1, r2 1, r3 2, r4 1, r5 1, r6 2, r7 1, r8 2).
- None of the removed TOC chunks was in any P9 top-5 list, before or after.
- Mean latency: 14.3 s per query (unchanged; see 7.2).
- **Sample queries:**
  - queries 1 and 3: unchanged top 3;
  - query 2 ("secondary crash prevention at the queue"): a new first result, SEC-CRASH-2023#p013#c00 (+0.921). This chunk's text changed with the re-chunking. The previous top 2 move to ranks 2 and 3.
- Outputs: `results/corpus/v02/retrieval_dev_report_v02.txt` and `sample_queries_v02.txt`. The previous run is in `results/corpus/v02/attempt6/`.
