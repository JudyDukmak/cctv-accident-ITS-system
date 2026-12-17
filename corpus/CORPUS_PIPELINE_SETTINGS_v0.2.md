# Corpus pipeline settings – v0.2

This document lists every setting of the procedure-corpus pipeline as it stands when corpus v0.2 was closed (attempt 11,
library sha256 `2698deb6…`), with the file and line where each is defined.

Line numbers refer to the files on 2026-12-10. Values marked **default** are not set in our code. Their values were
read from the installed packages (`.venv-event-service`) or from the database, unless a note says otherwise.

The pipeline is: `scripts/corpus_extract_text.py` → `scripts/corpus_chunk.py` → `scripts/load_procedure_chunks.py`
(models and table in `src/event_service/procedures.py`) → search in `src/event_service/procedures.py`, served by
`src/event_service/api.py`.

## 1. Extraction – `scripts/corpus_extract_text.py`

### 1.1 Inputs, outputs, document set

| Setting | Value | Where |
|---|---|---|
| Manifest | `corpus/corpus_manifest_v0.2.csv` | l.56 |
| Raw files | `corpus/raw/<doc_id>/` | l.57 |
| Output text | `corpus/text/v0.2/<doc_id>.jsonl` | l.58 |
| Reports | `results/corpus/v02/extraction_report_v02.txt`, `extraction_summary_v02.json`, `removed_lines_v02.txt`, `toc_removed_v02.txt`, `list_pages_removed_v02.txt` | l.59–63 |
| Documents processed | manifest rows with `inclusion_decision == include` (29) | l.928 (l.923 with `--docs`) |
| Source file per document | `download.json` files when that download succeeded; otherwise the single manually placed PDF | `source_files`, l.879 |
| QC sample | 3 random pages per document, `numpy.random.default_rng(0)` | l.932 |

### 1.2 PDF text

| Setting | Value | Where |
|---|---|---|
| Library | pdfplumber 0.11.11, `page.extract_text()` | l.143, l.161 |
| Rotated text | only upright characters are read: `page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))`. Non-upright characters (rotated figure labels and vertical table headings) are dropped and counted per page (`rotated_chars_dropped`). Exception: the table pages of section 1.7, where rotated headings are read | l.146–147 |
| `x_tolerance` / `y_tolerance` | **default** 3 / 3 (`pdfplumber.utils.text.DEFAULT_X_TOLERANCE`, `DEFAULT_Y_TOLERANCE`) | not set |
| Two-column pages | gutter = a 6-pt vertical band between 35% and 65% of the page width, crossed by ≤ max(3, 0.5%) of body characters, with 25–75% of characters on each side. The top and bottom 8% of the page are ignored, and pages with < 400 body characters are read as one column. Reading order: header band, left column, right column, footer band | `gutter_x` l.118, `pdf_pages` l.138 |
| OCR | none. A page without a text layer stays empty; a document is flagged "scanned" if > 50% of its pages have no text | `main` |

### 1.3 HTML text

| Setting | Value | Where |
|---|---|---|
| Parser | BeautifulSoup 4.15.0, `"html.parser"` | l.584 |
| Tags dropped | `script, style, nav, header, footer, aside, form, noscript, button` | `DROP_TAGS` l.107 |
| Content container | first of `<main>`, `<article>`, or an element whose id or class matches `^(main-?)?content(text\|div)?$` (case-insensitive: `content`, `contenttext`, `contentdiv`, `main-content`, `maincontent`) that holds ≥ 30% of the body text; else `<body>` | l.592–594 |
| Data-table row → one line, cells joined with `" \| "` | a row whose cells contain no nested `<table>` and are all ≤ 400 characters (otherwise it is treated as a layout row and its text is kept as blocks) | l.608 |
| Headings | `#` × level prefix (h1 = `# `) | `html_main_text` |
| Lists | `<ol>` items numbered (`3. `), `<ul>` items `- ` | `html_main_text` |
| One saved HTML file | = one "page" | `main` |

### 1.4 Cleaning (`clean_pages`, l.672). Rules in order

| Rule | Exact pattern / value | Applies to | Where |
|---|---|---|---|
| Form tail | `^(Form DOT F 1700\.7\b.*Reproduction of completed pages? authorized\.?\|Form DOT F 1700\.7(\s*\(8-72\))?\.?\|Reproduction of completed pages? authorized\.?)$` (case-insensitive) | PDF + HTML | `FORM_TAIL` l.105 |
| Navigation: symbols only | `^[\s\|\-–—]*$` | HTML | `NAV_ONLY_SYMBOLS` l.100 |
| Navigation: breadcrumb / pager prefix | `^(Home\s*>>\|Contents\s*>>\|<<\s*Contents\b\|>>\s*Next\b\|<<\s*Prev(ious)?\b\|Next\s*>>)` (case-insensitive) | HTML | `NAV_PREFIX` l.103 |
| Navigation: menu items | a line whose `\|`-separated items (after removing `<>«»`, lower-cased) are all in `NAV_ITEMS` = {previous, next, previous page, next page, back, top, back to top, return to top, table of contents, contents, skip, skip to content, to content, skip to main content, feedback, contact us, privacy policy, us dot home, fhwa home, operations home, home, accessibility, web policies & notices, web policies and notices, foia, site map, search, publications, print, united states department of transportation - federal highway administration (hyphen and en-dash forms)} | HTML | `NAV_ITEMS` l.94, `is_nav` l.627 |
| Foreign title | a `# ` (h1) line whose `norm_title` (lower-case, trailing `(...)` removed, only letters/digits and single spaces) equals the title of **another** manifest document is removed (publisher error, e.g. the TC title on a WZ page) | HTML | `norm_title` l.660, l.700–702; other documents' titles: `main` l.952 |
| Title once | a `# ` (h1) line already seen on an earlier page of the document is removed | HTML | l.703–707 |
| Page number: line pattern | `^\s*[-–]?\s*(page\s*)?\d{1,4}(\s*([-–/]\|of)\s*\d{1,4})?\s*[-–]?\s*$` (case-insensitive; "15", "8-12", "Page 12", "12 of 66", "2 / 84") | PDF | `PAGE_NUM_LINE` l.92 |
| Page number: position | only among the first / last **3** non-empty lines of a page | PDF | `EDGE_LINES` l.70 |
| Page number: sequence | the line must contain the number *PDF page index + offset*. The offset is the one found on the most pages among edge page-number lines, and it is used only if it holds on ≥ **50%** of the pages with text; otherwise nothing is removed | PDF | `page_number_offset` l.637, `SEQ_SHARE` l.69 |
| Table of contents: line | `^\S.*?(?:(?:\s?\.){3,}\|…{2,})\s*(\d{1,4}\|[ivxlc]{1,6})$` or `^\S.*\S(?: {2,}\|\t)\s*(\d{1,4}\|[ivxlc]{1,6})$` (case-insensitive) | PDF + HTML | `TOC_LINE` l.73 |
| Table of contents: page | a page is a TOC page if ≥ **60%** of its non-empty lines are TOC lines. Only there are the TOC lines and the heading `^(table of contents\|contents\|list of figures\|list of tables)$` removed | PDF + HTML | `TOC_PAGE_SHARE` l.76, `TOC_HEADING` l.75 |
| Repeated line: threshold | the normalised line occurs on **> 50%** of the pages | both | `REPEAT_SHARE` l.67, l.735 |
| Repeated line: minimum pages | HTML ≥ **4** pages, PDF ≥ **10** pages (shorter documents are skipped) | both | `MIN_PAGES_FOR_REPEAT` l.68 |
| Repeated line: normalisation | strip, collapse whitespace, lower-case, every digit run → `#` | both | `norm_line` l.110 |
| Repeated line: exceptions | never a key without a letter (`[^\W\d_]`); never a key of ≥ 200 characters; never a line matching `STRUCTURAL_LABEL_RE` = `^(Articles?\s+\d+\|(Standard\|Guidance\|Option\|Support):?\s*$\|CHAPTER\s+\d+[A-Z]?\|Section\s+\d+[A-Z]?\.\d+)` | both | l.735, l.623 |
| Running header odd/even | an edge line (first / last **3** non-empty lines) whose `edge_key` occurs on **> 50%** of the odd pages **or** > 50% of the even pages. `edge_key` = `norm_line` plus every stand-alone roman numeral (`\b[ivxlc]{1,6}\b`) → `#`. Same exceptions as repeated lines (key needs a letter other than `#`, < 200 characters, `STRUCTURAL_LABEL_RE` kept) | PDF ≥ 10 pages | `edge_key` l.666, l.736–760 |
| Hyphenation | `(\w)-\n([a-z])` → joined | both | `join_hyphens` l.114 |

### 1.5 Contents / index pages (`remove_list_pages`, l.766)

Runs on PDFs only, after `clean_pages` and before page selection (`main` l.955). A removed page gets empty text and is
then dropped.

| Setting | Value | Where |
|---|---|---|
| Zone | the first or last **15%** of the PDF pages (`ceil(0.15 × n)`) | `LIST_ZONE` l.78, l.775 |
| Anchor | one of the first 5 non-empty lines is only `^(contents\|table of contents\|index\|list of (figures\|tables\|exhibits))$` (case-insensitive) | `LIST_ANCHOR` l.79 |
| List line | ends with one or more page / section references: `\s{REF}(?:\s*,\s*{REF})*,?$`, REF = `(?:[A-Z]?\d{1,4}(?:\.\d{1,3})*(?:\s*[–-]\s*\d{1,4})?\|[ivxlc]{1,6})` ("4.1 General 41", "Police, 23, 56-58", "gantry signing 4.12.3, 4.12.5") | `_REF` l.82, `LIST_LINE` l.83 |
| Page removed | ≥ **50%** of its non-empty lines are list lines | `LIST_SHARE` l.78, `listy` l.780 |
| Continuation | from the anchor page, the following pages are removed while they stay in the same zone, are not protected and pass the 50% share; the first failing page stops it | l.787–800 |
| Protected | a page is never removed if one of its first 5 lines matches `^(\d+(\.\d+)*\.?\s+)?(appendix\|appendices\|references\|glossary\|definitions\|bibliography)\b` **and is not itself a list line** (so the contents entry "1.2 Definitions 11" does not protect a contents page) | `LIST_PROTECT` l.84, `protected` l.784 |

### 1.6 Page selection (`select_pages`, l.803)

The rules are checked in this order; the first that applies is used.

| Document | Rule | Where |
|---|---|---|
| any row whose `pages_included` cell starts `N-M` (EUEIP-RH-2021: `218-229`) | PDF pages N..M only | l.805 |
| any row whose `known_issues` contains "exclude Appendices B and C" (USFA-FA323) | cut from the **last** line matching `^\s*Appendix\s+B\b` to the end (the earlier matches are the contents) | l.810–824 |
| MUTCD-11-6O | from the line `^\s*CHAPTER\s+6O\b` to the line `^\s*CHAPTER\s+6P\b` (exclusive), cut at those lines | `MUTCD_START` l.89, `MUTCD_END` l.90 |
| TSM-CH8-2026 | pages with ≥ **3** matches of `\b(incidents?\|crash(?:es)?\|accidents?\|emergenc(?:y\|ies)\|unplanned (?:event\|closure)s?\|emergency services\|police\|breakdowns?\|collisions?)\b` (case-insensitive), on the cleaned text | `TSM_INCIDENT_RE` l.86, `TSM_MIN_HITS` l.88 |
| all others | all pages; empty pages are dropped | — |

### 1.7 Tables with rotated headings / mark columns (`process_table_page`, l.555)

Applied inside `pdf_pages` (l.149) to the pages listed in `TABLE_PAGES` (l.331), which come from the read-only
inventory `results/corpus/v02/rotated_pages_inventory_v02.md`. On such a page the text is: text above the table (the
table title "Table N-N …" joined into one line), the rewritten rows, text below the table (read as one column). Review
file `results/corpus/v02/rotated_tables_review_v02.md` and 150 dpi page images in `results/corpus/v02/rotated_tables/`
(`write_table_review` l.1026).

| Setting | Value | Where |
|---|---|---|
| Pages | `matrix`: TMC-OPS-HB pp. 100, 103, 113, 118, 121, 122, 123, 125, 128, 195, 196, 197; `table`: TMC-OPS-HB pp. 23, 24, EUEIP-RH-2021 p229; `remove`: CEDR-TIM-2011 p33 (meaning in cell shading); `keep`: EUEIP-RH-2021 p228 (user decision: extracted as a normal page, identical to attempt 9) | `TABLE_PAGES` l.331 |
| Table detection | `page.find_tables()` (default "lines" strategy: ruling lines); the table holding most rotated chars / marks is used | `_pick_table` l.405 |
| Cell text | `Table.extract(char_dir_rotated="btt")` ("ttb" was not needed); a cell holding rotated chars is re-read with `rotated_lines` (pdfplumber orders the words of a vertical label wrongly); a cell may hold rotated + upright text | `TABLE_TEXT` l.336, `_table_grid` l.387 |
| Rotated reader | non-upright chars grouped into x bands (x0 within 1.5 pt), split at vertical gaps > 6 pt; read bottom-to-top when the char matrix has b > 0, else top-to-bottom; adjacent bands (gap ≤ 3 pt, vertical overlap) merged into one label, "Re-" + "quirements" → "Requirements" | `rotated_lines` l.184, `_merge_adjacent` l.221 |
| Marks | `X x ✓ ✔ √ ü ●` (matrix), plus `O M` for the mark-inside-a-cell check | `MATRIX_MARKS` l.180, `TABLE_MARKS` l.335 |
| Matrix: method 1 | prototype: column headings = rotated lines on the most common bottom edge (±3 pt); a mark goes to the heading whose x range (±2 pt) holds its centre and to the row whose y range holds it; rows start at a section number (`ROW_NUM_RE`) | `reconstruct_matrix_table` l.239 |
| Matrix: method 2 + agreement | extract_table cells; headings matched to method 1 by their letter multiset; per row (by section number) the set of marked columns must be identical in both methods, and the row counts equal. Otherwise the table text is removed and logged "table removed: methods disagree" with the differing rows | `_matrix_lines` l.427 |
| Matrix: groups, categories | group headings = upright header cells spanning heading columns; categories = rotated text of the ruled cells left of the mark columns, carried down through merged cells; a ruled cell clears deeper category columns it spans (`_carry`). The prototype's categories are only compared and logged | `_matrix_lines`, `_carry` l.354 |
| Matrix: output | `Table columns: <group>: <col>; <col>. <group>: …` then per row `<section> (Category: <category>) — <group>: <marked cols>. <group>: <marked cols>.` (a group with no mark is omitted) | `_matrix_lines` |
| Other tables: checks | table found from ruling lines; title / header / label / category cells are real words: every word in the vocabulary and none a reversed vocabulary word; every row has the header's cell count; every mark inside a cell. Any FAIL → the table text is removed with the reason | `_table_lines` l.498, `_words_ok` l.376 |
| Other tables: output | label column = last column under the first header cell, or the next column if that one is filled in < 50% of rows; earlier columns = category (carried down); later columns = `<header>: <cell>.`; one line per row `<label> (<first header>: <category>) — <header>: <cell>. …` | `_table_lines` |
| Vocabulary | lower-case words of `corpus/chunks/v0.2_attempt9/library_v0.2.jsonl` without the chunks that overlap a table page (12,542 words) | `VOCAB_LIBRARY` l.66, `table_vocab` l.342 |
| Elsewhere | rotated characters stay dropped (figure labels) | `pdf_pages` |

## 2. Chunking – `scripts/corpus_chunk.py`

| Setting | Value | Where |
|---|---|---|
| Inputs / outputs | manifest v0.2, `corpus/text/v0.2/`, `corpus/chunks/library_v0.2.jsonl`, `results/corpus/v02/dedup_log_v02.csv`, `dedup_removed_v02.txt`, `chunking_report_v02.txt` | l.43–48 |
| Documents | include rows of the manifest | l.307 |
| Tokenizer | `Qwen/Qwen3-4B`, `tokenizer.json` only, revision `1cfa9a7208912126459214e8b04321603b3df60c` (pinned in `configs/procedure_models.json` l.16–20), counted **without** special tokens | l.49, `load_tokenizer` l.59, l.161 |
| Min / max tokens | **300 / 500** | l.50 |
| Overlap | **0** | l.50 |
| Units | heading (markdown `#` line, or a numbered heading of ≤ 60 characters per `HEAD_NUM_RE`, or a short ALL-CAPS line of 4–80 characters **that has at least one word of 2+ letters** (`[^\W\d_]{2,}`; a row of marks "X X X X X" is not a heading), l.80–82); step (`STEP_RE`: `1.`, `2)`, `a.`, `-`, `•`, `Step 3:` …); table row (contains `" \| "`); paragraph (other lines, joined with `\n`) | `is_heading` l.70, `HEAD_NUM_RE` l.55, `STEP_RE` l.54, `units_of` l.85 |
| Label lines | a line matching `^(Standard\|Guidance\|Option\|Support):\s*$` always starts a new paragraph | `LABEL_RE` l.53, l.104 |
| Splitting | a unit > 500 tokens is split: steps, rows and paragraphs at sentence ends (`(?<=[.!?])\s+(?=[A-Z0-9(])`), then at line breaks, then words; headings > 500 by `hard_split` | `split_sentences` l.138, `hard_split` l.122, `chunk_doc` l.165 |
| Packing | units are added while the chunk stays ≤ 500; a heading closes the chunk if it already has ≥ 300 tokens; a chunk < 300 is merged into the next (else the previous) chunk of the same document when the result is ≤ 500; chunks never cross documents | `chunk_doc` l.165 |
| section_path | the last 3 headings (each cut to 80 characters), joined with " > " | `chunk_doc` |
| timeline_stage | the document's `timeline_stages` from the manifest | `main` |
| Chunk ID | `<doc_id>#p<page_start:03d>#c<index:02d>`, where index = position among the chunks starting on that page | l.225 |
| Chunk sha256 | sha256 of the UTF-8 chunk text | l.228 |
| Dedup: exact | same sha256 → keep one | `dedup` l.237 |
| Dedup: near | Jaccard of **5**-word shingles (`\w+`, lower-case) ≥ **0.9**. Pre-filter: shingles shared by ≤ 200 chunks, and shared count ≥ 0.9 × max(sizes) × 0.5 | `shingles` l.232, l.265, l.269, l.276 |
| Dedup: keep priority | higher tier (A > B > C; unknown last) → newer year → smaller chunk_id | `TIER_RANK` l.51, `rank` l.238–240 |
| Dedup log | `kept` = the final surviving chunk; `compared_with` = the chunk the similarity was measured against | l.332 |

## 3. Embedding, table and indexes – `src/event_service/procedures.py`, `scripts/load_procedure_chunks.py`

| Setting | Value | Where |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `configs/procedure_models.json` l.3–5, loaded in `procedures.py` l.60 |
| Vector dimension | **384** | `procedures.py` l.26 (`EMBED_DIM`); config l.7 |
| Device | **CPU** (hard-coded `device="cpu"`); installed torch is 2.15.0+cpu (CUDA not available in this venv); torch threads 16 (**default**) | l.60, l.67 |
| Passages | no instruction, `normalize_embeddings=True`, `batch_size=32` | l.71 |
| Queries | prefix `"Represent this sentence for searching relevant passages: "`, normalised, batch size **default** 32 | l.75–76; config l.8 |
| Max sequence length | **default** 512 tokens (embedder `max_seq_length` and reranker `max_length`, read from the loaded models) | not set |
| Offline loading | `HF_HUB_OFFLINE=1` set by `offline_hf()` | l.126–128 |
| Table | `procedure_chunks`: `chunk_id` text PK, `doc_id` text, `section_path` text, `page_start` int, `page_end` int, `timeline_stage` text, `n_tokens` int, `text` text, `tsv` tsvector **generated** `to_tsvector('english', text)` stored, `embedding vector(384)`, `corpus_version` text, `sha256` text | `procedures.py` l.31–44 |
| GIN index | `ix_procedure_chunks_tsv` on `tsv`; text-search config `english` (in the generated column; server default `pg_catalog.english`) | l.45 |
| HNSW index | `ix_procedure_chunks_embedding_hnsw` on `embedding`, `vector_cosine_ops`. `m` and `ef_construction` are **default**: the index has no reloptions (checked in `pg_class`); pgvector 0.8.7's documented defaults are m = 16, ef_construction = 64 (taken from the pgvector documentation, not read from the server) | l.46–47 |
| HNSW search | `hnsw.ef_search` = **default** 40 (read from the server); `hnsw.iterative_scan` = off | not set |
| Other index | `ix_procedure_chunks_doc_id` (btree) | l.48 |
| Loading | full reload in one transaction (delete all rows, insert the library with `corpus_version 'v0.2'`); rollback if the events / status-change counts change | `load_procedure_chunks.py` |
| Server | PostgreSQL 16.16, pgvector extension 0.8.7 | read from the server |

## 4. Retrieval – `src/event_service/procedures.py`, `search_procedures` (l.79)

| Setting | Value | Where |
|---|---|---|
| FTS candidates | **20**: `websearch_to_tsquery('english', q)`, ranked by `ts_rank_cd` (ties by chunk_id) | `FTS_K` l.27, l.85–87 |
| Vector candidates | **20**: cosine distance `<=>` to the query embedding | `VEC_K` l.27, l.89–91 |
| Fusion | Reciprocal Rank Fusion, score = Σ 1 / (**60** + rank) | `RRF_K` l.27, l.96 |
| Reranked | the fused top **20** | `RERANK_K` l.27 |
| Reranker | `BAAI/bge-reranker-base`, revision `2cfc18c9415c912f9d8155881c133215df768a70`, CPU, `CrossEncoder.predict` batch size **default** 32, max length **default** 512 | config l.11–13; l.67; l.105 |
| Final top-k | `k` parameter: **5** by default in `search_procedures` and in `GET /procedures/search` (API allows 1–20) | l.79; `api.py` l.251 |
| Score threshold | **none** (results are only sorted by reranker score) | — |
| rerank=False | the RRF score is returned instead | l.107–108 |

## 5. Current counts (corpus v0.2 closed, attempt 11)

| | Value |
|---|---|
| Include documents | 29 (manifest: 40 rows, 11 exclude) |
| Pages extracted | 787 |
| Chunks before / after dedup | 1,774 / 1,743 (23 exact + 8 near removed) |
| Tokens (after dedup) | 689,494 |
| Library | `corpus/chunks/library_v0.2.jsonl`, sha256 `2698deb624aa30d5acf4fd1da0bc27fc8e9197bf4bd8876b90bf01a358bd1265` |
| Database rows | 1,743 (`corpus_version` v0.2, 29 doc_ids) |

| doc_id | chunks | doc_id | chunks |
|---|---|---|---|
| TIM-HB-2010 | 147 | TIM-PR-RES-2008 | 128 |
| TIM-BP-2010 | 175 | TIM-INTRO-2022 | 4 |
| TIM-PR-INFO-2008 | 60 | EDC6-CAD-2022 | 3 |
| TIM-PR-TC-2008 | 43 | TIM-FSI-2010 | 27 |
| TIM-PR-HAZMAT-2008 | 57 | TMC-OPS-HB | 200 |
| ICS-GUIDE-2006 | 68 | FMOH-CH10 | 21 |
| TIM-PM-WEB | 2 | NUG-2007 | 4 |
| TIM-PM-2015 | 48 | USFA-FA323 | 50 |
| CAD-TMC-2020 | 45 | TSM-CH8-2026 | 99 |
| VIDEO-SHARE-2021 | 3 | EU-886-2013 | 11 |
| MUTCD-11-6O | 6 | TIM-PR-WZ-2008 | 67 |
| CEDR-TIM-2011 | 85 | WHO-GP-2021 | 31 |
| SEC-CRASH-2023 | 54 | EUEIP-RH-2021 | 15 |
| SSP-FOG-2010 | 47 | | |
| SSP-HB-2008 | 152 | QC-LAWS-2009 | 91 |
| | | **Total (29 documents)** | **1,743** |
