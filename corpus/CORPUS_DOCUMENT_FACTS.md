# Corpus v0.2 – document facts

Generated 2026-12-13 (read-only). One section per included document of `corpus/corpus_manifest_v0.2.csv` (29 of 40 rows have `inclusion_decision = include`).

**Sources used, and nothing else:**

- `corpus/corpus_manifest_v0.2.csv`: doc_id, title, format.
- `corpus/raw/<doc_id>/`: the source files. PDF page counts and outlines were read with pdfplumber 0.11.11 (`.venv-event-service`); the number of HTML files is the number of `.htm`/`.html` files the extraction used.
- `corpus/text/v0.2/<doc_id>.jsonl`: the extracted, cleaned text (one record per PDF page or HTML file). "In the corpus" means the page or file has a record here. Headings, outline checks and quotes come from this text.
- Table `procedure_chunks` in the `accident_events` database (read with `SELECT doc_id, count(*), sum(n_tokens) … GROUP BY doc_id`). All rows have `corpus_version` v0.2.
- Run traces: every `*.json` except `summary.json` in `results/assistant/dev_runs_v1`, `results/assistant/dev_runs_v1_1`, `results/assistant/dev_runs_v1_2`, `results/assistant/dev_runs_v1_3`, `results/assistant/dev_runs_v1_4`, `results/assistant/dev_runs_v1_4_smoke`, `results/assistant/dev_runs_v1_a1_smoke`, `results/assistant/dev_runs_v1_a6_smoke`, `results/assistant/heldout_runs_v1` (145 question runs, 61 `search_procedures` calls, 131 final reports).

**Definitions**

- *Pages*: PDF page numbers are 1-based positions in the PDF file, not the printed page numbers. For HTML, one saved file is one page (the extraction rule).
- *Headings* (item 2): for HTML, the `#` heading lines in the extracted text; for PDF, the outline entries whose target page is in the corpus and whose title appears in the extracted text of that page or the next one (compared in lower case, letters and digits only). Only the **three top-most heading levels present in the document** are listed, indented by level; the number of deeper headings left out is given. MUTCD "Standard:/Guidance:/Option:/Support:" outline entries are paragraph labels, not headings, and are not listed.
- *Quote* (item 4): copied by script from the extracted text, from the first to the last word shown; line breaks inside the quote were replaced by a single space; nothing else was changed (spelling and errors are the source's). Where the document has no statement of purpose, this is said, and the opening text is shown only for orientation.
- *Times returned*: one count per chunk of the document in the `results` of one `search_procedures` call (so one call can count a document up to k times). *Question runs* = number of trace files in which at least one chunk was returned.
- *Times cited*: one count per chunk_id of the document listed in a step's `chunk_ids` in the **final** report (`report` field of the trace; runs without a valid final report count nothing). All 46 citations are in `applicable_procedure`. *Reports* = number of final reports citing the document.
- Each repeat (run1, run2, run3) and each folder is counted separately. The smoke folders are included because they match `dev_runs_v1*`; their contribution is shown in the table at the end.

## Summary

| doc_id | pages in corpus | chunks | tokens | times returned | times cited |
|---|---|---:|---:|---:|---:|
| TIM-HB-2010 | 108 of 116 PDF pages | 147 | 57,656 | 12 | 9 |
| TIM-BP-2010 | 9 of 9 HTML files | 175 | 70,041 | 6 | 2 |
| TIM-PR-INFO-2008 | 16 of 16 HTML files | 60 | 24,927 | 15 | 12 |
| TIM-PR-TC-2008 | 12 of 12 HTML files | 43 | 16,250 | 7 | 0 |
| TIM-PR-HAZMAT-2008 | 12 of 12 HTML files | 57 | 23,226 | 6 | 0 |
| ICS-GUIDE-2006 | 60 of 64 PDF pages | 68 | 27,316 | 0 | 0 |
| TIM-PM-WEB | 1 of 1 HTML files | 2 | 636 | 0 | 0 |
| TIM-PM-2015 | 13 of 13 HTML files | 48 | 18,823 | 0 | 0 |
| CAD-TMC-2020 | 8 of 8 HTML files | 45 | 17,736 | 0 | 0 |
| VIDEO-SHARE-2021 | 2 of 2 PDF pages | 3 | 895 | 0 | 0 |
| MUTCD-11-6O | 3 of 204 PDF pages | 6 | 2,528 | 2 | 0 |
| CEDR-TIM-2011 | 82 of 84 PDF pages | 85 | 32,996 | 0 | 0 |
| SEC-CRASH-2023 | 58 of 66 PDF pages | 54 | 20,989 | 6 | 0 |
| SSP-FOG-2010 | 9 of 9 HTML files | 47 | 17,392 | 40 | 13 |
| SSP-HB-2008 | 9 of 9 HTML files | 152 | 61,083 | 9 | 0 |
| QC-LAWS-2009 | 9 of 9 HTML files | 91 | 34,275 | 21 | 5 |
| TIM-PR-RES-2008 | 12 of 12 HTML files | 128 | 49,633 | 7 | 0 |
| TIM-INTRO-2022 | 2 of 2 PDF pages | 4 | 1,295 | 0 | 0 |
| EDC6-CAD-2022 | 2 of 2 PDF pages | 3 | 1,105 | 0 | 0 |
| TIM-FSI-2010 | 8 of 8 HTML files | 27 | 10,898 | 0 | 0 |
| TMC-OPS-HB | 194 of 198 PDF pages | 200 | 80,052 | 3 | 0 |
| FMOH-CH10 | 1 of 1 HTML files | 21 | 8,851 | 20 | 5 |
| NUG-2007 | 2 of 2 PDF pages | 4 | 1,184 | 0 | 0 |
| USFA-FA323 | 41 of 45 PDF pages | 50 | 21,291 | 0 | 0 |
| TSM-CH8-2026 | 54 of 611 PDF pages | 99 | 37,071 | 2 | 0 |
| EU-886-2013 | 5 of 5 PDF pages | 11 | 4,610 | 0 | 0 |
| TIM-PR-WZ-2008 | 10 of 10 HTML files | 67 | 28,061 | 1 | 0 |
| WHO-GP-2021 | 33 of 36 PDF pages | 31 | 13,266 | 0 | 0 |
| EUEIP-RH-2021 | 12 of 366 PDF pages | 15 | 5,408 | 0 | 0 |
| **Total** | | **1,743** | **689,494** | **157** | **46** |

15 of 29 documents were returned at least once; 6 were cited in a final report. Never returned: ICS-GUIDE-2006, TIM-PM-WEB, TIM-PM-2015, CAD-TMC-2020, VIDEO-SHARE-2021, CEDR-TIM-2011, TIM-INTRO-2022, EDC6-CAD-2022, TIM-FSI-2010, NUG-2007, USFA-FA323, EU-886-2013, WHO-GP-2021, EUEIP-RH-2021.

## 1. TIM-HB-2010

**1. Document**

- doc_id: `TIM-HB-2010`
- Title: Traffic Incident Management Handbook
- Format: PDF (`TIMHandbook.pdf`); manifest: PDF (TRD: 116 pages)
- Source: 116 PDF pages
- In the corpus: 108 pages: 1, 3, 5, 7, 9, 11–29, 31–49, 51–114, 116
- Not in the corpus: 2, 4, 6, 8, 10, 30, 50, 115

**2. Headings**

No outline (the PDF has no outline). Pages in the corpus: 1, 3, 5, 7, 9, 11–29, 31–49, 51–114, 116.

**3. procedure_chunks**

- 147 chunks, 57,656 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract), p. 9:

> The 2010 version of the TIM Handbook includes the latest advances in TIM programs and practices across the country and offers insights into the latest innovations in TIM tools and technologies. The 2010 TIM Handbook also features a parallel, web-based version that may be conveniently bookmarked, browsed, or keyword-searched for quick reference. This version supersedes the Freeway Incident Management Handbook (published by FHWA in 1991) and the TIM Handbook (published by FHWA in 2000).

**5. Usage in our runs**

- Returned by `search_procedures`: **12** times, in 12 question runs. By question: a7 (11), d6 (1).
- Cited in a final report: **9** times, in 9 reports. By question: a7 (8), d6 (1).
  Reports: `dev_runs_v1/a7.json`, `dev_runs_v1_1/a7.json`, `dev_runs_v1_2/run1/a7.json`, `dev_runs_v1_3/run1/a7.json`, `dev_runs_v1_3/run2/a7.json`, `dev_runs_v1_3/run3/a7.json`, `dev_runs_v1_4/run1/d6.json`, `dev_runs_v1_4/run2/a7.json`, `dev_runs_v1_4/run3/a7.json`.

## 2. TIM-BP-2010

**1. Document**

- doc_id: `TIM-BP-2010`
- Title: Best Practices in Traffic Incident Management
- Format: HTML; manifest: HTML; PDF 1.3 MB
- Source: 9 HTML files: `000_index.htm`, `001_ch1.htm`, `002_ch2.htm`, `003_ch3.htm`, `004_ch4.htm`, `005_ch5.htm`, `006_appa.htm`, `007_appb.htm`, `008_appc.htm`
- In the corpus: 9 files (pages 1–9, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 37 of 37; deeper headings not listed: 0.

- Best Practices in Traffic Incident Management — `000_index.htm` (page 1)
  - Table of Contents — `000_index.htm` (page 1)
  - LIST OF TABLES — `000_index.htm` (page 1)
  - SI\* (MODERN METRIC) CONVERSION FACTORS — `000_index.htm` (page 1)
  - LIST OF ABBREVIATIONS — `000_index.htm` (page 1)
  - INTRODUCTION — `001_ch1.htm` (page 2)
    - Report Purpose and Contents — `001_ch1.htm` (page 2)
    - Target Audience — `001_ch1.htm` (page 2)
  - TASK-SPECIFIC CHALLENGES AND STRATEGIES — `002_ch2.htm` (page 3)
    - Detection and Verification — `002_ch2.htm` (page 3)
    - Traveler Information — `002_ch2.htm` (page 3)
    - Response — `002_ch2.htm` (page 3)
    - Scene Management and Traffic Control — `002_ch2.htm` (page 3)
    - Quick Clearance and Recovery — `002_ch2.htm` (page 3)
  - CROSS-CUTTING CHALLENGES AND STRATEGIES — `003_ch3.htm` (page 4)
    - Agency Relations — `003_ch3.htm` (page 4)
    - Training — `003_ch3.htm` (page 4)
    - Communications — `003_ch3.htm` (page 4)
    - Technology — `003_ch3.htm` (page 4)
    - Performance Measurement — `003_ch3.htm` (page 4)
    - Program Resources and Funding — `003_ch3.htm` (page 4)
  - CONCLUDING REMARKS — `004_ch4.htm` (page 5)
    - Best Practice TIM Tools and Strategies — `004_ch4.htm` (page 5)
    - Implementation — `004_ch4.htm` (page 5)
  - REFERENCES — `005_ch5.htm` (page 6)
  - APPENDIX A: TRAFFIC INCIDENT MANAGEMENT PERSONNEL CONTACTS — `006_appa.htm` (page 7)
  - APPENDIX B: ADDITIONAL TASK-SPECIFIC CHALLENGES AND STRATEGIES — `007_appb.htm` (page 8)
    - Detection and Verification — `007_appb.htm` (page 8)
    - Traveler Information — `007_appb.htm` (page 8)
    - Response — `007_appb.htm` (page 8)
    - Scene Management and Traffic Control — `007_appb.htm` (page 8)
  - APPENDIX C: ADDITIONAL CROSS-CUTTING CHALLENGES AND STRATEGIES — `008_appc.htm` (page 9)
    - Agency Relations — `008_appc.htm` (page 9)
    - Communications — `008_appc.htm` (page 9)
    - Technology — `008_appc.htm` (page 9)
    - Performance Measurement — `008_appc.htm` (page 9)
    - Program Resources and Funding — `008_appc.htm` (page 9)

**3. procedure_chunks**

- 175 chunks, 70,041 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract), page 1, `000_index.htm`:

> Traffic incident management (TIM) is a planned and coordinated program to detect and remove incidents and restore traffic capacity as safely and quickly as possible. Over time, various tools and strategies have been developed and implemented in an effort to improve overall TIM efforts. This report describes task-specific and cross-cutting issues or challenges commonly encountered by TIM responders in the performance of their duties, and novel and/or effective strategies for overcoming these issues and challenges (i.e., best practices).

**5. Usage in our runs**

- Returned by `search_procedures`: **6** times, in 6 question runs. By question: a1 (2), a2 (3), h1 (1).
- Cited in a final report: **2** times, in 2 reports. By question: a1 (1), h1 (1).
  Reports: `dev_runs_v1_4/run1/a1.json`, `heldout_runs_v1/run1/h1.json`.

## 3. TIM-PR-INFO-2008

**1. Document**

- doc_id: `TIM-PR-INFO-2008`
- Title: Information Sharing for Traffic Incident Management (Primer)
- Format: HTML; manifest: HTML
- Source: 16 HTML files: `000_toc.htm`, `001_default.htm`, `002_letter.htm`, `003_10.htm`, `004_20.htm`, `005_30.htm`, `006_40.htm`, `007_References.htm`, `008_24.htm`, `009_32.htm`, `010_37.htm`, `011_39.htm`, `012_22.htm`, `013_23.htm`, `014_35.htm`, `015_36.htm`
- In the corpus: 16 files (pages 1–16, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 53 of 102; deeper headings not listed: 49.

- INFORMATION SHARING FOR TRAFFIC INCIDENT MANAGEMENT — `000_toc.htm` (page 1)
  - 1.0 INTRODUCTION — `003_10.htm` (page 4)
    - Purpose of This Document — `003_10.htm` (page 4)
    - Target Audience — `003_10.htm` (page 4)
    - Structure of this Guidebook — `003_10.htm` (page 4)
  - 2.0 INFORMATION EXCHANGE BY PUBLIC AND PRIVATE RESPONDERS — `004_20.htm` (page 5)
    - Traffic Incident Management Concepts — `004_20.htm` (page 5)
    - The Incident Command System and Unified Command — `004_20.htm` (page 5)
    - Information Sharing Practices 3,6,7 — `004_20.htm` (page 5)
    - Information Sharing Case Studies — `004_20.htm` (page 5)
  - 3.0 INFORMATION COLLECTION AND DISTRIBUTION PRACTICES THAT MAXIMIZE SAFETY AND FACILITATE QUICK CLEARANCE — `005_30.htm` (page 6)
    - The Incident Timeline 16 — `005_30.htm` (page 6)
    - Information Collection — `005_30.htm` (page 6)
    - Information Dissemination — `005_30.htm` (page 6)
    - Identification of Relevant Stakeholders — `005_30.htm` (page 6)
    - Coordination between Public Safety and Transportation Agencies — `005_30.htm` (page 6)
    - Institutional Arrangement and Agreements — `005_30.htm` (page 6)
    - Training and Debriefings — `005_30.htm` (page 6)
    - Performance Measurement and Continuous Improvement Best Practices — `005_30.htm` (page 6)
    - Information Sharing Best Practices — `005_30.htm` (page 6)
  - 4.0 BARRIERS TO INFORMATION SHARING — `006_40.htm` (page 7)
    - Administrative/Institutional Barriers — `006_40.htm` (page 7)
    - Operational Barriers — `006_40.htm` (page 7)
    - Technological Barriers — `006_40.htm` (page 7)
  - 5.0 REFERENCES AND SUGGESTED READING — `007_References.htm` (page 8)
  - Suggested Reading — `007_References.htm` (page 8)
  - NCHRP Report 520 Case Studies — `008_24.htm` (page 9)
  - Additional Case Studies — `008_24.htm` (page 9)
    - Kentucky’s Intelligence Fusion Center 8 — `008_24.htm` (page 9)
    - FDOT District Five and Florida Highway Patrol 9 — `008_24.htm` (page 9)
    - SAFECOM10, 11 — `008_24.htm` (page 9)
  - CAD and ATMS — `009_32.htm` (page 10)
    - State of Utah — `009_32.htm` (page 10)
    - State of Washington 13 — `009_32.htm` (page 10)
  - Improving Information Dissemination Between Incident Responders — `009_32.htm` (page 10)
  - Improving Information Dissemination to the Public — `010_37.htm` (page 11)
  - Real-Time State Police CAD Data and Richmond District TMC – Virginia — `011_39.htm` (page 12)
  - Integrated Incident Management System – New York City — `011_39.htm` (page 12)
    - Combined Transportation, Emergency, and Communications Center – Texas — `011_39.htm` (page 12)
    - Portland Dispatch Center Consortium – Oregon — `011_39.htm` (page 12)
    - CAD – CARS Integration – Washington — `011_39.htm` (page 12)
  - Incident Command System — `012_22.htm` (page 13)
  - Unified Command — `012_22.htm` (page 13)
  - Face-to-Face — `013_23.htm` (page 14)
  - On Scene — `013_23.htm` (page 14)
  - Shared Facilities — `013_23.htm` (page 14)
  - Planning/Debriefing Sessions — `013_23.htm` (page 14)
  - Remote Voice — `013_23.htm` (page 14)
    - Land-line Telephones — `013_23.htm` (page 14)
    - Wireless Telephones — `013_23.htm` (page 14)
    - Land Mobile Radios — `013_23.htm` (page 14)
  - Electronic Text — `013_23.htm` (page 14)
  - Other Media and Advanced Systems — `013_23.htm` (page 14)

**3. procedure_chunks**

- 60 chunks, 24,927 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose (section "Purpose of This Document"), page 4, `003_10.htm`:

> The purpose of this document is to identify and summarize information needs of public and private incident responders. It describes how information is obtained and shared during an event in order to best support safe, quick response and safe passage for the motoring public. Additionally this document addresses technical and institutional barriers to information exchange as well as methods devised to overcome these barriers.

**5. Usage in our runs**

- Returned by `search_procedures`: **15** times, in 15 question runs. By question: a1 (6), a2 (9).
- Cited in a final report: **12** times, in 12 reports. By question: a1 (5), a2 (7).
  Reports: `dev_runs_v1/a1.json`, `dev_runs_v1/a2.json`, `dev_runs_v1_2/run2/a2.json`, `dev_runs_v1_2/run3/a2.json`, `dev_runs_v1_3/run1/a1.json`, `dev_runs_v1_3/run1/a2.json`, `dev_runs_v1_3/run2/a2.json`, `dev_runs_v1_3/run3/a1.json`, `dev_runs_v1_4/run2/a1.json`, `dev_runs_v1_4/run2/a2.json`, `dev_runs_v1_4/run3/a2.json`, `dev_runs_v1_a1_smoke/a1.json`.

## 4. TIM-PR-TC-2008

**1. Document**

- doc_id: `TIM-PR-TC-2008`
- Title: Traffic Control Concepts for Incident Clearance (Primer)
- Format: HTML; manifest: HTML
- Source: 12 HTML files: `000_default.htm`, `001_trd.htm`, `002_letter.htm`, `003_10.htm`, `004_20.htm`, `005_30.htm`, `006_40.htm`, `007_50.htm`, `008_60.htm`, `009_70.htm`, `010_80.htm`, `011_references.htm`
- In the corpus: 12 files (pages 1–12, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 40 of 40; deeper headings not listed: 0.

- TRAFFIC CONTROL CONCEPTS FOR INCIDENT CLEARANCE — `000_default.htm` (page 1)
  - Quality Assurance Statement — `001_trd.htm` (page 2)
  - Technical Report Documentation — `001_trd.htm` (page 2)
  - 1.0 INTRODUCTION — `003_10.htm` (page 4)
    - Purpose of This Document — `003_10.htm` (page 4)
    - Target Audience — `003_10.htm` (page 4)
    - Structure of this Guidebook — `003_10.htm` (page 4)
  - 2.0 LAWS/POLICIES — `004_20.htm` (page 5)
    - Move Over Laws — `004_20.htm` (page 5)
    - Move It (aka Steer It/Clear It) Laws — `004_20.htm` (page 5)
    - Authority Removal (aka Hold Harmless) and Authority Tow Laws — `004_20.htm` (page 5)
    - Open Roads Policies — `004_20.htm` (page 5)
  - 3.0 INCIDENT RESPONDERS — `005_30.htm` (page 6)
    - Operations Personnel — `005_30.htm` (page 6)
    - Fire Responders — `005_30.htm` (page 6)
    - Secondary Responders — `005_30.htm` (page 6)
  - 4.0 ASSIGNMENT OF TRAFFIC CONTROL FUNCTIONS WITHIN THE INCIDENT COMMAND SYSTEM — `006_40.htm` (page 7)
  - 5.0 ROLE OF TRAFFIC CONTROL DEVICES AS WARNINGS FOR APPROACHING TRAFFIC — `007_50.htm` (page 8)
    - Personal Protection Equipment (PPE) — `007_50.htm` (page 8)
    - Vehicle Lights and Flares — `007_50.htm` (page 8)
    - Arrow Panels — `007_50.htm` (page 8)
    - Changeable Message Signs — `007_50.htm` (page 8)
    - Shadow Vehicles — `007_50.htm` (page 8)
    - Flaggers — `007_50.htm` (page 8)
    - Signs — `007_50.htm` (page 8)
    - Highway Advisory Radio — `007_50.htm` (page 8)
    - Traffic Cones and Barridcades — `007_50.htm` (page 8)
    - Emergency Vehicles — `007_50.htm` (page 8)
  - 6.0 MONITORING AND ADJUSTING TRAFFIC CONTROL — `008_60.htm` (page 9)
  - 7.0 INCIDENT RECOVERY — `009_70.htm` (page 10)
  - 8.0 MAINTENANCE OF TRAFFIC BEST PRACTICES — `010_80.htm` (page 11)
    - National Emphasis — `010_80.htm` (page 11)
    - Laws — `010_80.htm` (page 11)
    - Expanding Role of Freeway Service Patrols — `010_80.htm` (page 11)
    - Temporary Traffic Control Plan Guidance — `010_80.htm` (page 11)
    - Active Traffic Management — `010_80.htm` (page 11)
    - Planning, Cooperation and Coordination — `010_80.htm` (page 11)
    - Training — `010_80.htm` (page 11)
  - 9.0 REFERENCES AND FURTHER READING — `011_references.htm` (page 12)
    - Other Suggested Readings — `011_references.htm` (page 12)

**3. procedure_chunks**

- 43 chunks, 16,250 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract), page 2, `001_trd.htm`:

> This document discusses various aspects of traffic control for incidents with the focus on the traffic control roles and responsibilities of the responders as well as the safety of the responders and the motoring public. It also recognizes that active traffic management is necessary to meet the fluctuating needs of the scene and to minimize clearance and recovery time. An overview of popular state laws and policies enacted to support safe, quick clearance is provided.

**5. Usage in our runs**

- Returned by `search_procedures`: **7** times, in 5 question runs. By question: d4 (4), d6 (3).
- Cited in a final report: 0 times.

## 5. TIM-PR-HAZMAT-2008

**1. Document**

- doc_id: `TIM-PR-HAZMAT-2008`
- Title: Traffic Incident Management in Hazardous Materials Spills in Incident Clearance (Primer)
- Format: HTML; manifest: HTML
- Source: 12 HTML files: `000_default.htm`, `001_trd.htm`, `002_letter.htm`, `003_10.htm`, `004_20.htm`, `005_30.htm`, `006_40.htm`, `007_50.htm`, `008_60.htm`, `009_70.htm`, `010_references.htm`, `011_glossary.htm`
- In the corpus: 12 files (pages 1–12, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 30 of 32; deeper headings not listed: 2.

- TRAFFIC INCIDENT MANAGEMENT IN HAZARDOUS MATERIALS SPILLS IN INCIDENT CLEARANCE — `000_default.htm` (page 1)
  - Quality Assurance Statement — `001_trd.htm` (page 2)
  - Technical Report Documentation — `001_trd.htm` (page 2)
  - 1.0 INTRODUCTION — `003_10.htm` (page 4)
    - Purpose of This Document — `003_10.htm` (page 4)
    - Target Audience — `003_10.htm` (page 4)
    - Structure of this Guidebook — `003_10.htm` (page 4)
  - 2.0 TYPES OF HAZARDOUS MATERIALS AND — `004_20.htm` (page 5)
    - Understanding Hazardous Material Spills — `004_20.htm` (page 5)
    - DOT Hazard Classes (Categories Based On Physical and Chemical Properties) — `004_20.htm` (page 5)
  - 3.0 HAZARD RECOGNITION AT THE SCENE — `005_30.htm` (page 6)
  - 4.0 HAZARD MATERIALS INCIDENT CLEARANCE COMPLIANCE REQUIREMENTS — `006_40.htm` (page 7)
    - Safety Regulations — `006_40.htm` (page 7)
    - HAZWOPER Requirements — `006_40.htm` (page 7)
    - Medical Surveillance Requirement — `006_40.htm` (page 7)
    - Respiratory Protection Requirements — `006_40.htm` (page 7)
    - National Tow Truck Driver Certification — `006_40.htm` (page 7)
    - Response Management and Clean-up Regulations — `006_40.htm` (page 7)
    - Sizing-up a Spill — `006_40.htm` (page 7)
    - Containment and Confinement — `006_40.htm` (page 7)
    - Disposal Guidelines — `006_40.htm` (page 7)
  - 5.0 AVAILABLE PRODUCT SAMPLES FOR CONTAINING/CONFINING A HAZARDOUS MATERIAL SPILL — `007_50.htm` (page 8)
  - 6.0 DOCUMENTED PRACTICES FOR HAZARDOUS MATERIALS INCIDENT CLEARANCE — `008_60.htm` (page 9)
  - 7.0 CLARIFICATION AND USE OF THE U.S. DOT EMERGENCY RESPONSE GUIDEBOOK (ERG) — `009_70.htm` (page 10)
    - Basics of the ERG — `009_70.htm` (page 10)
    - Intended Use of the ERG — `009_70.htm` (page 10)
    - Clarification of Coverage — `009_70.htm` (page 10)
    - Companion Resources — `009_70.htm` (page 10)
  - 8.0 REFERENCES AND SUGGESTED READING — `010_references.htm` (page 11)
  - 9.0 GLOSSARY OF TERMS — `011_glossary.htm` (page 12)

**3. procedure_chunks**

- 57 chunks, 23,226 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); sentences 5-7 of the abstract, page 2, `001_trd.htm`:

> This document deals with the protocol and necessary knowledge required by transportation operations personnel, and first responders, such as fire-rescue and police when dealing with hazardous materials spills on the roadway, especially vehicle fluids. It provides basic knowledge necessary for transportation first responders to enable them to make proper decisions in the identification of the material and on how such spills can be safely handled. It also highlights quick, safe clearance policies and practices of transportation (DOT) operations personnel when only vehicular fluid spills are involved.

**5. Usage in our runs**

- Returned by `search_procedures`: **6** times, in 3 question runs. By question: d1 (6).
- Cited in a final report: 0 times.

## 6. ICS-GUIDE-2006

**1. Document**

- doc_id: `ICS-GUIDE-2006`
- Title: Simplified Guide to the Incident Command System for Transportation Professionals
- Format: PDF (`ICS-GUIDE-2006.pdf`); manifest: PDF
- Source: 64 PDF pages
- In the corpus: 60 pages: 1–3, 7–62, 64
- Not in the corpus: 4–6, 63

**2. Headings**

No outline (the PDF outline is empty). Pages in the corpus: 1–3, 7–62, 64.

**3. procedure_chunks**

- 68 chunks, 27,316 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose, p. 3:

> The purpose of this Simplified Guide is to introduce the ICS to stakeholders who may be called upon to provide specific expertise, assistance, or material during highway incidents but who may be largely unfamiliar with ICS organization and operations. These stakeholders include transportation agencies and companies involved in towing and recovery, as well as elected officials and government agency managers at all levels. This document may also be beneficial to public safety professionals, who are familiar with ICS but may not fully understand how ICS concepts are applicable to transportation agencies.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 7. TIM-PM-WEB

**1. Document**

- doc_id: `TIM-PM-WEB`
- Title: TIM Performance Measures (web page)
- Format: HTML; manifest: HTML
- Source: 1 HTML files: `000_performance_measures.htm`
- In the corpus: 1 files (pages 1–1, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h2; headings listed: 3 of 3; deeper headings not listed: 0.

- Performance Measures to Improve TIM — `000_performance_measures.htm` (page 1)
  - Related Information — `000_performance_measures.htm` (page 1)
  - Contact Us — `000_performance_measures.htm` (page 1)

**3. procedure_chunks**

- 2 chunks, 636 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

No statement of purpose or abstract in the extracted text (one web page). Opening text, for orientation only (page 1, `000_performance_measures.htm`):

> TIM programs must rely on efficient data collection, analysis, and reporting to measure performance and identify opportunities to improve. However, performance management through enhanced data collection remains elusive in many jurisdictions that either do not collect TIM data, collect data for a small percentage of traffic incidents, or collect inconsistent and inaccurate data that may mislead the direction for program improvement. FHWA promotes the adoption of four national TIM performance measures:

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 8. TIM-PM-2015

**1. Document**

- doc_id: `TIM-PM-2015`
- Title: Process for Establishing, Implementing, and Institutionalizing a TIM Performance Measurement Program
- Format: HTML; manifest: HTML
- Source: 13 HTML files: `000_index.htm`, `001_notice.htm`, `002_form.htm`, `003_intro.htm`, `004_step1.htm`, `005_step2.htm`, `006_step3.htm`, `007_step4.htm`, `008_step5.htm`, `009_step6.htm`, `010_summary.htm`, `011_appa.htm`, `012_appb.htm`
- In the corpus: 13 files (pages 1–13, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 37 of 80; deeper headings not listed: 43.

- Process for Establishing, Implementing, and Institutionalizing a Traffic Incident Management Performance Measurement Program — `000_index.htm` (page 1)
  - Table of Contents — `000_index.htm` (page 1)
  - List of Figures — `000_index.htm` (page 1)
  - List of Tables — `000_index.htm` (page 1)
  - Notice — `001_notice.htm` (page 2)
  - Quality Assurance Statement — `001_notice.htm` (page 2)
  - Technical Report Documentation Page — `002_form.htm` (page 3)
  - Introduction — `003_intro.htm` (page 4)
    - Organization — `003_intro.htm` (page 4)
    - Supporting Documentation — `003_intro.htm` (page 4)
  - STEP 1: Review Traffic Incident Management Performance Measures, Definitions, and Data Requirements — `004_step1.htm` (page 5)
    - In addition, there are different ways of characterizing secondary crashes, including: — `004_step1.htm` (page 5)
    - Examples of data elements for characterizing Traffic Incident Management performance include: — `004_step1.htm` (page 5)
  - STEP 2: Determine What Data are Available — `005_step2.htm` (page 6)
    - Transportation Data — `005_step2.htm` (page 6)
    - Law Enforcement Data — `005_step2.htm` (page 6)
    - Combination of Transportation and Law Enforcement Data — `005_step2.htm` (page 6)
    - Other Data Sources — `005_step2.htm` (page 6)
    - Checklist of Data Elements — `005_step2.htm` (page 6)
  - STEP 3: Collect and Manage Data — `006_step3.htm` (page 7)
    - Collect Data — `006_step3.htm` (page 7)
    - Using or Integrating Multiple Sources — `006_step3.htm` (page 7)
    - Data Collection Specific to Secondary Crashes — `006_step3.htm` (page 7)
    - Manage Data — `006_step3.htm` (page 7)
    - Agency Examples — `006_step3.htm` (page 7)
  - STEP 4: Analyze Data and Report Performance — `007_step4.htm` (page 8)
    - Traffic Incident Management Performance Analysis — `007_step4.htm` (page 8)
    - Traffic Incident Management Performance Reporting — `007_step4.htm` (page 8)
  - STEP 5: Engage Partners in Discussions about Traffic Incident Management Performance — `008_step5.htm` (page 9)
    - Engage Partners in the Traffic Incident Management Performance Measurement Discussion — `008_step5.htm` (page 9)
    - Share Traffic Incident Management Goals and Objectives — `008_step5.htm` (page 9)
    - Discuss Agency Roles and Coordination — `008_step5.htm` (page 9)
    - Seek to Fill Data Gaps Through Data Sharing and Integration — `008_step5.htm` (page 9)
  - STEP 6: Formalize or Institutionalize Traffic Incident Management Performance Measurement — `009_step6.htm` (page 10)
  - Summary — `010_summary.htm` (page 11)
  - Appendix A—Checklist of Data Elements by Source — `011_appa.htm` (page 12)
  - Appendix B—References — `012_appb.htm` (page 13)

**3. procedure_chunks**

- 48 chunks, 18,823 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); second paragraph of the abstract, page 3, `002_form.htm`:

> The purpose of this document is to provide a user friendly, easy-to-apply process for establishing, implementing, and institutionalizing a local, regional, or State TIM performance measurement program. The process presented here is based on approaches, practices, techniques, and technologies that have been or can be applied to support a successful TIM performance measures program.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 9. CAD-TMC-2020

**1. Document**

- doc_id: `CAD-TMC-2020`
- Title: Integrating Computer-Aided Dispatch Data with Traffic Management Centers (Primer)
- Format: HTML; manifest: HTML (8 pages downloaded); PDF 7.8 MB not downloaded
- Source: 8 HTML files: `000_index.htm`, `001_chap1.htm`, `002_chap2.htm`, `003_chap3.htm`, `004_chap4.htm`, `005_chap5.htm`, `006_chap6.htm`, `007_foreword.htm`
- In the corpus: 8 files (pages 1–8, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 45 of 63; deeper headings not listed: 18.

- Integrating Computer-Aided Dispatch Data with Traffic Management Centers — `000_index.htm` (page 1)
  - Table of Contents — `000_index.htm` (page 1)
  - List of Figures — `000_index.htm` (page 1)
  - List of Tables — `000_index.htm` (page 1)
  - Chapter 1. Introduction — `001_chap1.htm` (page 2)
    - Integrated Public Safety-Transportation Agency Data — `001_chap1.htm` (page 2)
    - Primer Objectives — `001_chap1.htm` (page 2)
  - Chapter 2. Sharing Data to Improve Traffic Incident Management — `002_chap2.htm` (page 3)
    - Incident Data — `002_chap2.htm` (page 3)
    - Incident Data Standards and Data Interoperability — `002_chap2.htm` (page 3)
    - Key Benefits of Sharing Computer-Aided Dispatch Incident Data — `002_chap2.htm` (page 3)
    - Relevant Data for Transportation Operations — `002_chap2.htm` (page 3)
  - Methods for Sharing Incident Data — `002_chap2.htm` (page 3)
    - Level 1 — `002_chap2.htm` (page 3)
    - Level 2 — `002_chap2.htm` (page 3)
    - Level 3 — `002_chap2.htm` (page 3)
    - Level 4 — `002_chap2.htm` (page 3)
    - Traffic Management Center Functions that Rely on Traffic Incident Management Data — `002_chap2.htm` (page 3)
  - Chapter 3. Evolution of Computer-Aided Dispatch Data Sharing — `003_chap3.htm` (page 4)
    - Early Computer-Aided Dispatch Traffic Management Center Data Sharing Studies — `003_chap3.htm` (page 4)
    - Current State of the Practice — `003_chap3.htm` (page 4)
    - Security of Sensitive Computer-Aided Dispatch Data — `003_chap3.htm` (page 4)
    - Ongoing Efforts to Expand Computer-Aided Dispatch-Traffic Management Center Data Integration — `003_chap3.htm` (page 4)
  - Chapter 4. Making the Case for Computer-Aided Dispatch-Traffic Management Center Integration — `004_chap4.htm` (page 5)
    - Benefits of Computer-Aided Dispatch Integration for Law Enforcement and Public Safety Agencies — `004_chap4.htm` (page 5)
    - Benefits of Computer-Aided Dispatch Integration for Transportation Operations — `004_chap4.htm` (page 5)
    - Enabling Successful Computer-Aided Dispatch Integration — `004_chap4.htm` (page 5)
  - Chapter 5. Challenges — `005_chap5.htm` (page 6)
    - Overcoming Institutional Barriers and Processes — `005_chap5.htm` (page 6)
    - Addressing Data Security and Access to Sensitive Data — `005_chap5.htm` (page 6)
    - Overcoming Data and Technology Compatibility Challenges — `005_chap5.htm` (page 6)
    - Summary of Innovative Approaches to Addressing Challenges — `005_chap5.htm` (page 6)
  - Chapter 6. Strategies to Advance Computer-Aided Dispatch Data Integration — `006_chap6.htm` (page 7)
    - Track and Report on Traffic Incident Management Performance — `006_chap6.htm` (page 7)
    - Establish a Business Case for Computer-Aided Dispatch Integration — `006_chap6.htm` (page 7)
    - Outreach and Engagement — `006_chap6.htm` (page 7)
    - Peer Exchanges and Site Visits — `006_chap6.htm` (page 7)
    - Standards Organizations — `006_chap6.htm` (page 7)
  - Foreword — `007_foreword.htm` (page 8)
    - Notice — `007_foreword.htm` (page 8)
    - Quality Assurance Statement — `007_foreword.htm` (page 8)
    - Non-Binding Contents — `007_foreword.htm` (page 8)
  - Technical Report Documentation Page — `007_foreword.htm` (page 8)
  - SI (Modern Metric) — `007_foreword.htm` (page 8)
  - Conversion Factors — `007_foreword.htm` (page 8)

**3. procedure_chunks**

- 45 chunks, 17,736 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract), page 8, `007_foreword.htm`:

> This Primer describes how integrating data from law enforcement and public safety computer-aided dispatch systems with transportation operating systems can improve incident response, help to save responder lives, and improve safety for travelers on the network. It presents several successful case studies of data sharing partnerships that have resulted in improved operational information as well as improved decision-making data for travelers. The Primer presents several practices that have advanced data sharing relationships between public safety agencies and transportation operating agencies.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 10. VIDEO-SHARE-2021

**1. Document**

- doc_id: `VIDEO-SHARE-2021`
- Title: Video Sharing Technology Enhances Traffic Incident Management
- Format: PDF (`VIDEO-SHARE-2021.pdf`); manifest: PDF fact sheet
- Source: 2 PDF pages
- In the corpus: 2 pages: 1–2

**2. Headings**

No outline (the PDF has no outline). Pages in the corpus: 1–2.

**3. procedure_chunks**

- 3 chunks, 895 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

No statement of purpose or abstract in the extracted text; the only "This fact sheet is intended…" sentence is the legal notice on page 2, cut off by the two-column layout. Opening text, for orientation only (p. 1):

> A picture is worth a thousand words, especially in the traffic incident management (TIM) world, where images from the scene can help responders and transportation management center (TMC) operators alike. Video sharing allows responders to better plan their response, which ultimately improves safety and promotes safe, quick clearance.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 11. MUTCD-11-6O

**1. Document**

- doc_id: `MUTCD-11-6O`
- Title: MUTCD 11th Edition, Part 6 (Chapter 6O: Traffic Incident Management Areas)
- Format: PDF (`MUTCD-11-6O.pdf`); manifest: PDF (Part 6 about 382k characters)
- Source: 204 PDF pages
- In the corpus: 3 pages: 90–92
- Not in the corpus: the other 201 pages

**2. Headings**

From the PDF outline: 1048 entries, 25 pointing to pages in the corpus, 6 of them headings found in the extracted text. Levels shown: 2, 3; headings listed: 6; deeper headings not listed: 0.
19 outline entries that are only paragraph labels (Standard/Guidance/Option/Support) are not listed.

- CHAPTER 6O. CONTROL OF TRAFFIC THROUGH TRAFFIC INCIDENT MANAGEMENT AREAS — p. 90
  - Section 6O.01 General — p. 90
  - Section 6O.02 Major Traffic Incidents — p. 91
  - Section 6O.03 Intermediate Traffic Incidents — p. 92
  - Section 6O.04 Minor Traffic Incidents — p. 92
  - Section 6O.05 Use of Emergency-Vehicle Lighting — p. 92

**3. procedure_chunks**

- 6 chunks, 2,528 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

No statement of purpose or abstract for Chapter 6O in the extracted text. The closest is paragraph 05 of Section 6O.01 (a "Support" paragraph on the functions of TTC). Paragraph 05, for orientation only (p. 90):

> 05 The primary functions of TTC at a traffic incident management area are to inform road users of the incident and to provide guidance information on the path to follow through the incident area. Alerting road users and establishing a well-defined path to guide road users through the incident area will serve to protect the incident responders and those involved in working at the incident scene and will aid in moving road users expeditiously past or around the traffic incident, will reduce the likelihood of secondary traffic crashes, and will preclude unnecessary use of the surrounding local road system.

**5. Usage in our runs**

- Returned by `search_procedures`: **2** times, in 2 question runs. By question: h1 (2).
- Cited in a final report: 0 times.

## 12. CEDR-TIM-2011

**1. Document**

- doc_id: `CEDR-TIM-2011`
- Title: Best practice in European traffic incident management
- Format: PDF (`CEDR-TIM-2011.pdf`); manifest: PDF, 84 pages
- Source: 84 PDF pages
- In the corpus: 82 pages: 2–5, 7–84
- Not in the corpus: 1, 6

**2. Headings**

No outline (the PDF has no outline). Pages in the corpus: 2–5, 7–84.

**3. procedure_chunks**

- 85 chunks, 32,996 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose (Executive summary, paragraph E.4), p. 3:

> This document is the final report deliverable from CEDR SP2 task group 13 (Incident and Emergency Management) in Thematic Domain Operation. It is supported by an earlier interim report analysing a web-based survey on traffic incident management in CEDR member states. The strategy for task 13 was developed by the preceding SP1 task group O5 (Traffic Incident Management).

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 13. SEC-CRASH-2023

**1. Document**

- doc_id: `SEC-CRASH-2023`
- Title: Secondary Crash Research: A Multistate Analysis
- Format: PDF (`SEC-CRASH-2023.pdf`); manifest: PDF
- Source: 66 PDF pages
- In the corpus: 58 pages: 1–3, 5, 7, 9–11, 13–15, 17–21, 23–39, 41–63, 65–66
- Not in the corpus: 4, 6, 8, 12, 16, 22, 40, 64

**2. Headings**

From the PDF outline: 49 entries, 49 pointing to pages in the corpus, 49 of them headings found in the extracted text. Levels shown: 1, 2, 3; headings listed: 45; deeper headings not listed: 4.

- Chapter 1. Introduction — p. 13
  - Research Objective — p. 14
  - Overview of Approach — p. 14
  - Organization of Report — p. 14
- Chapter 2. Collection, Uniformization, and Enrichment of Secondary Crash Data — p. 17
  - Gather Crash Data — p. 17
  - Uniformize Crash Data — p. 17
  - Enrich Crash Data — p. 18
  - Verify Secondary Crash Data — p. 19
  - Summary and Discussion — p. 21
- Chapter 3: Analysis of Secondary Crash Data — p. 23
  - Descriptive Statistics — p. 23
    - Verified Secondary Crash Dataset — p. 23
    - Comparison of Original Versus Verified Secondary Crash Datasets — p. 34
  - Cluster Analysis for Crash Factors — p. 36
  - Summary and Discussion — p. 39
- Chapter 4. Secondary Crash Case Studies — p. 41
  - Case Study Involving Secondary Crash Type 1: Rear-End in Slowing Traffic Adjacent to Prior Crash — p. 43
    - Description of Primary Incident — p. 43
    - Description of Secondary Crash — p. 44
    - Discussion — p. 45
  - Case Study Involving Secondary Crash Type 1: Rear-End in Queue Upstream of Prior Crash and Type 2: Crash with Vehicle Involved in Prior Crash — p. 45
    - Description of Primary Incident — p. 45
    - Description of Secondary Crashes — p. 45
    - Discussion — p. 46
  - Case Study Involving Secondary Crash Type 4: Collision with Debris From Prior Crash — p. 47
    - Description of Primary Incident — p. 47
    - Description of Secondary Crash — p. 48
    - Discussion — p. 48
  - Case Study Involving Secondary Crash Type 5: Lane Change Sideswipe near Prior Incident — p. 49
    - Description of Primary Incident — p. 49
    - Description of Secondary Crash — p. 49
    - Discussion — p. 50
  - Case Study Involving Secondary Crash Types 1, 4, and 6: Collision with Responder at Prior Incident — p. 51
    - Description of Primary Incident — p. 52
    - Description of Secondary Crashes — p. 52
    - Discussion — p. 53
  - Case Study Involving Secondary Crash Types 1, 2, 5, 6 and Type 3: Single Vehicle Versus Fixed Object — p. 54
    - Description of Primary Incident — p. 54
    - Description of Secondary Crashes — p. 55
    - Discussion — p. 59
- Chapter 5. Conclusions and Possible Next Steps — p. 61
  - Conclusions — p. 61
  - Future Research — p. 62
- References — p. 65

**3. procedure_chunks**

- 54 chunks, 20,989 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract), p. 3:

> Traffic incidents can lead to driver distractions and traffic queues that can then result in subsequent or secondary crashes. A secondary crash is defined as a crash that occurs as a result of an original crash either within the crash scene or within the queue or backup in either direction. Programmatic approaches to identify and document the occurrence of secondary crashes through traffic crash reports and advanced traffic management systems are on the rise nationally. This research leveraged these data collection approaches to create a multistate dataset on secondary crashes to better understand factors surrounding the occurrence of these types of crashes through descriptive statistics and case studies.

**5. Usage in our runs**

- Returned by `search_procedures`: **6** times, in 3 question runs. By question: d2 (6).
- Cited in a final report: 0 times.

## 14. SSP-FOG-2010

**1. Document**

- doc_id: `SSP-FOG-2010`
- Title: Field Operations Guide for Safety/Service Patrols
- Format: HTML; manifest: HTML; PDF 1.5 MB
- Source: 9 HTML files: `000_index.htm`, `001_notice.htm`, `002_form.htm`, `003_s1.htm`, `004_s2.htm`, `005_s3.htm`, `006_s4.htm`, `007_s5.htm`, `008_checklists.htm`
- In the corpus: 9 files (pages 1–9, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 85 of 85; deeper headings not listed: 0.

- Field Operations Guide for Safety/Service Patrols — `000_index.htm` (page 1)
  - Table of Contents — `000_index.htm` (page 1)
  - Notice — `001_notice.htm` (page 2)
  - Technical Report Documentation Page — `002_form.htm` (page 3)
- The Basics — `003_s1.htm` (page 4)
  - Introduction — `003_s1.htm` (page 4)
    - Basic FFS/SP Program Functions — `003_s1.htm` (page 4)
    - FFS/SP Operator Overview and Functions — `003_s1.htm` (page 4)
  - How to Use this Guide — `003_s1.htm` (page 4)
    - Intended Audience and Use — `003_s1.htm` (page 4)
    - Using the FOG in the Field — `003_s1.htm` (page 4)
    - Why Use the FOG — `003_s1.htm` (page 4)
- Operator Information — `004_s2.htm` (page 5)
  - Pretrip Inspection — `004_s2.htm` (page 5)
  - Personal Safety — `004_s2.htm` (page 5)
    - High-Visibility Apparel / Safety Vest — `004_s2.htm` (page 5)
    - Personal Safety Items — `004_s2.htm` (page 5)
    - General Operator Safety — `004_s2.htm` (page 5)
  - Priorities at an Incident — `004_s2.htm` (page 5)
  - Operating in the Interest of Safety — `004_s2.htm` (page 5)
  - Traffic Laws — `004_s2.htm` (page 5)
  - Proper Patrol Procedures — `004_s2.htm` (page 5)
  - Leaving and Entering the Travel Lanes — `004_s2.htm` (page 5)
  - Operator Safety Guidelines for Motorist Assists — `004_s2.htm` (page 5)
  - Transporting Stranded Motorists — `004_s2.htm` (page 5)
    - Transporting/Assisting Pedestrians (No Vehicle Present) — `004_s2.htm` (page 5)
  - Motorist-Aid Provider Protocol — `004_s2.htm` (page 5)
  - Push Bumper — `004_s2.htm` (page 5)
- Emergency Temporary Traffic Control — `005_s3.htm` (page 6)
  - Temporary Traffic Control at a Traffic Incident Management Area — `005_s3.htm` (page 6)
  - Safe Vehicle Placement — `005_s3.htm` (page 6)
  - Emergency Light Use — `005_s3.htm` (page 6)
  - Arrow Panel Use — `005_s3.htm` (page 6)
  - Traffic Cone Placement — `005_s3.htm` (page 6)
    - Traffic Cone Placement for Lane-Blocking Incidents — `005_s3.htm` (page 6)
  - Positive Traffic Control — `005_s3.htm` (page 6)
  - Advance Warning and Queue Protection — `005_s3.htm` (page 6)
  - Dismantling the Incident Scene — `005_s3.htm` (page 6)
- Incident Actions — `006_s4.htm` (page 7)
  - Abandoned Vehicles — `006_s4.htm` (page 7)
  - Disabled Vehicles — `006_s4.htm` (page 7)
    - Relocating Vehicles from Hazardous Locations — `006_s4.htm` (page 7)
    - Basic Assistance — `006_s4.htm` (page 7)
  - Traffic Crashes — `006_s4.htm` (page 7)
    - Working with Other Responders — `006_s4.htm` (page 7)
    - Relocating Crash Vehicles — `006_s4.htm` (page 7)
    - Vehicle Fires — `006_s4.htm` (page 7)
  - Truck Crashes — `006_s4.htm` (page 7)
  - Vehicle Fluid Spill Mitigation — `006_s4.htm` (page 7)
  - Incidents Involving Hazardous Materials — `006_s4.htm` (page 7)
  - Removing Debris — `006_s4.htm` (page 7)
  - Road Closures and Detours — `006_s4.htm` (page 7)
  - Communication — `006_s4.htm` (page 7)
    - Radio Communication — `006_s4.htm` (page 7)
  - Incident Documentation — `006_s4.htm` (page 7)
- Reference — `007_s5.htm` (page 8)
  - Incident Management Structure — `007_s5.htm` (page 8)
    - National Incident Management System (NIMS) — `007_s5.htm` (page 8)
    - Incident Command System (ICS) — `007_s5.htm` (page 8)
  - Traffic Incident Classification — `007_s5.htm` (page 8)
  - Vehicle Identification Guide — `007_s5.htm` (page 8)
  - Multilingual Assistance — `007_s5.htm` (page 8)
- FREE SERVICE — `007_s5.htm` (page 8)
- SERVICIO GRATIS — `007_s5.htm` (page 8)
- SERVICE LIBRE — `007_s5.htm` (page 8)
- FREIER SERVICE — `007_s5.htm` (page 8)
- SERVIZIO LIBERO — `007_s5.htm` (page 8)
- SERVIÇO LIVRE — `007_s5.htm` (page 8)
  - Coverage Map — `007_s5.htm` (page 8)
  - Important Contacts — `007_s5.htm` (page 8)
  - Terms and Acronyms — `007_s5.htm` (page 8)
- Field Operations Guide for Safety/Service Patrols – Checklists and Visor Cards — `008_checklists.htm` (page 9)
  - Checklists — `008_checklists.htm` (page 9)
    - Vehicle Positioning Checklist — `008_checklists.htm` (page 9)
    - Personnel Checklist — `008_checklists.htm` (page 9)
    - Considerations Checklist — `008_checklists.htm` (page 9)
    - Haz-Mat Safety Checklist — `008_checklists.htm` (page 9)
    - Non-Cargo Fluid Spill Quick Action Guide Checklist — `008_checklists.htm` (page 9)
    - Push Bumper Checklist — `008_checklists.htm` (page 9)
  - Visor Cards — `008_checklists.htm` (page 9)
    - ETTC for Shoulder Assist Visor Card — `008_checklists.htm` (page 9)
    - ETTC for Lane Blocking Incident Visor Card — `008_checklists.htm` (page 9)
    - Traffic Cone Placement Visor Card — `008_checklists.htm` (page 9)
    - Incident Classification Visor Card — `008_checklists.htm` (page 9)
    - Incident Priorities Visor Card — `008_checklists.htm` (page 9)

**3. procedure_chunks**

- 47 chunks, 17,392 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract) (the first sentence is ungrammatical in the source), page 3, `002_form.htm`:

> FHWA produced this guide was developed for use by Safety/Service Patrol operators and supervisors. It is expected that Safety/Service Patrol personnel will carry the guide in their vehicle to use as a quick reference while performing patrol tasks. They should refer to this guide on a regular basis as a refresher on steps and tasks associated with managing incidents—particularly for those situations not encountered every day. This guide is not designed to stand alone, but in conjunction with training and exercises that will indoctrinate the Safety/Service patrol operators into these good practices as well as Agency formal Standard Operating Guidelines or Procedures.

**5. Usage in our runs**

- Returned by `search_procedures`: **40** times, in 38 question runs. By question: a1 (8), a7 (11), d1 (3), d2 (3), d4 (3), h1 (5), h8 (7).
- Cited in a final report: **13** times, in 13 reports. By question: a1 (4), a7 (1), d1 (2), h1 (2), h8 (4).
  Reports: `dev_runs_v1_1/a1.json`, `dev_runs_v1_2/run1/a1.json`, `dev_runs_v1_2/run2/a1.json`, `dev_runs_v1_2/run3/a1.json`, `dev_runs_v1_4/run1/a7.json`, `dev_runs_v1_4/run1/h8.json`, `dev_runs_v1_4/run2/d1.json`, `dev_runs_v1_4/run2/h8.json`, `dev_runs_v1_4/run3/d1.json`, `dev_runs_v1_4/run3/h8.json`, `dev_runs_v1_4_smoke/h8.json`, `heldout_runs_v1/run2/h1.json`, `heldout_runs_v1/run3/h1.json`.

## 15. SSP-HB-2008

**1. Document**

- doc_id: `SSP-HB-2008`
- Title: Service Patrol Handbook
- Format: HTML; manifest: HTML
- Source: 9 HTML files: `000_index.htm`, `001_fsp1_0.htm`, `002_technical.htm`, `003_fsp2_0.htm`, `004_fsp3_0.htm`, `005_fsp4_0.htm`, `006_fsp5_0.htm`, `007_fsp6_0.htm`, `008_fsp7_0.htm`
- In the corpus: 9 files (pages 1–9, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 103 of 109; deeper headings not listed: 6.

- Preface — `000_index.htm` (page 1)
- Table of Contents — `000_index.htm` (page 1)
- List of Figures — `000_index.htm` (page 1)
- Chapter 1. Overview — `001_fsp1_0.htm` (page 2)
- Technical Report Documentation Page — `002_technical.htm` (page 3)
- Chapter 2. Current Service Patrol Situational Analysis — `003_fsp2_0.htm` (page 4)
  - 2.1 Background, Objectives, and Scope — `003_fsp2_0.htm` (page 4)
    - 2.1.1 Traffic Congestion Trends — `003_fsp2_0.htm` (page 4)
    - 2.1.2 Growth of Service Patrol Programs — `003_fsp2_0.htm` (page 4)
    - 2.1.3 Benefits and Services of Service Patrols — `003_fsp2_0.htm` (page 4)
    - 2.1.4 Fundamental Components of a Service Patrol — `003_fsp2_0.htm` (page 4)
    - 2.1.5 Need for Consistency — `003_fsp2_0.htm` (page 4)
  - 2.2 Description of Current Service Patrols and Operational Constraints — `003_fsp2_0.htm` (page 4)
    - 2.2.1 Typical Services — `003_fsp2_0.htm` (page 4)
    - 2.2.2 Examples of Service that Range Beyond the Typical — `003_fsp2_0.htm` (page 4)
    - 2.2.3 Most Common Hours of Operation — `003_fsp2_0.htm` (page 4)
    - 2.2.4 Resources Typically Found with Current Service Patrols — `003_fsp2_0.htm` (page 4)
    - 2.2.5 Personnel Found on Today’s Service Patrols — `003_fsp2_0.htm` (page 4)
    - 2.2.6 Public Private Partnerships — `003_fsp2_0.htm` (page 4)
    - 2.2.7 Limitations — `003_fsp2_0.htm` (page 4)
  - 2.3 User Profiles/Classifications — `003_fsp2_0.htm` (page 4)
    - 2.3.1 State and Local Transportation Agencies — `003_fsp2_0.htm` (page 4)
    - 2.3.2 State and Local Law Enforcement — `003_fsp2_0.htm` (page 4)
    - 2.3.3 Fire and Rescue Services — `003_fsp2_0.htm` (page 4)
    - 2.3.4 Towing and Recovery Companies — `003_fsp2_0.htm` (page 4)
    - 2.3.5 Public and Private Information Services — `003_fsp2_0.htm` (page 4)
    - 2.3.6 Travelers and Other Users — `003_fsp2_0.htm` (page 4)
  - 2.4 Support Environment — `003_fsp2_0.htm` (page 4)
    - 2.4.1 Oversight — `003_fsp2_0.htm` (page 4)
    - 2.4.2 Facilities and Equipment — `003_fsp2_0.htm` (page 4)
    - 2.4.3 Communications — `003_fsp2_0.htm` (page 4)
    - 2.4.4 Funding — `003_fsp2_0.htm` (page 4)
    - 2.4.5 Contracting Mechanisms — `003_fsp2_0.htm` (page 4)
    - 2.4.6 Standard Operating Procedures and Guidelines — `003_fsp2_0.htm` (page 4)
    - 2.4.7 MOUs and Mutual-Aid Agreements — `003_fsp2_0.htm` (page 4)
    - 2.4.8 Outreach and Calling for Service — `003_fsp2_0.htm` (page 4)
    - 2.4.9 Summary — `003_fsp2_0.htm` (page 4)
- Chapter 3. Full-Function Service Patrol Justification and Nature of Changes — `004_fsp3_0.htm` (page 5)
  - 3.1 Justification — `004_fsp3_0.htm` (page 5)
    - 3.1.1 The Congestion Initiative — `004_fsp3_0.htm` (page 5)
    - 3.1.2 How Service Patrols Aid Transportation — `004_fsp3_0.htm` (page 5)
    - 3.1.3 Measuring Performance – Service Patrol — `004_fsp3_0.htm` (page 5)
    - 3.1.4 Measuring Performance – Contract Service Patrols — `004_fsp3_0.htm` (page 5)
    - 3.1.5 Benefit-Cost Ratio — `004_fsp3_0.htm` (page 5)
    - 3.1.6 Strategic Highway Safety Planning and Other Initiatives — `004_fsp3_0.htm` (page 5)
    - 3.1.7 Department of Homeland Security Mandate — `004_fsp3_0.htm` (page 5)
    - 3.1.8 Other Functions or Needs Service Patrols Fill — `004_fsp3_0.htm` (page 5)
  - 3.2 Changes Required for Migration to Full-Function Service Patrol — `004_fsp3_0.htm` (page 5)
    - 3.2.1 Overview of Baseline, Mid-level, and Full-Function Service Patrols — `004_fsp3_0.htm` (page 5)
    - 3.2.2 Fundamental Functional Needs — `004_fsp3_0.htm` (page 5)
    - 3.2.3 Personnel Needs — `004_fsp3_0.htm` (page 5)
    - 3.2.4 Operations Needs — `004_fsp3_0.htm` (page 5)
    - 3.2.5 Support Needs — `004_fsp3_0.htm` (page 5)
  - 3.3 Change Priorities — `004_fsp3_0.htm` (page 5)
    - 3.3.1 Essential Features — `004_fsp3_0.htm` (page 5)
    - 3.3.2 Desired Features — `004_fsp3_0.htm` (page 5)
    - 3.3.3 Optional Features — `004_fsp3_0.htm` (page 5)
  - 3.4 Changes Considered but not Included — `004_fsp3_0.htm` (page 5)
  - 3.5 Assumptions and Constraints — `004_fsp3_0.htm` (page 5)
- Chapter 4. Full-Function Service Patrol Concept — `005_fsp4_0.htm` (page 6)
  - 4.1 Background, Objectives, and Scope of an FFSP — `005_fsp4_0.htm` (page 6)
  - 4.2 Operational Policies and Constraints — `005_fsp4_0.htm` (page 6)
    - 4.2.1 Funding — `005_fsp4_0.htm` (page 6)
    - 4.2.2 Public Private Partnership — `005_fsp4_0.htm` (page 6)
    - 4.2.3 Educating Decision-Makers and Stakeholders — `005_fsp4_0.htm` (page 6)
    - 4.2.4 Institutional Coordination — `005_fsp4_0.htm` (page 6)
    - 4.2.5 Operational Policies and Program Cost — `005_fsp4_0.htm` (page 6)
    - 4.2.6 Program Administration and Operational Roles — `005_fsp4_0.htm` (page 6)
    - 4.2.7 Towing Company Constraints — `005_fsp4_0.htm` (page 6)
  - 4.3 Description of Full-Function Service Patrols — `005_fsp4_0.htm` (page 6)
    - 4.3.1 Hours of Operation — `005_fsp4_0.htm` (page 6)
    - 4.3.2 Service Area — `005_fsp4_0.htm` (page 6)
    - 4.3.3 Frequency of Coverage — `005_fsp4_0.htm` (page 6)
    - 4.3.4 Guidelines for Developing Vehicle Requirements — `005_fsp4_0.htm` (page 6)
    - 4.3.5 Guidelines for Developing Equipment Requirements — `005_fsp4_0.htm` (page 6)
    - 4.3.6 FFSP Operator Visibility Requirements and Apparel — `005_fsp4_0.htm` (page 6)
    - 4.3.7 Procedural Development Guidelines — `005_fsp4_0.htm` (page 6)
    - 4.3.8 Initial Operator Qualifications — `005_fsp4_0.htm` (page 6)
    - 4.3.9 Operator Certifications and Training — `005_fsp4_0.htm` (page 6)
    - 4.3.10 Costs — `005_fsp4_0.htm` (page 6)
    - 4.3.11 Communications and Dispatching — `005_fsp4_0.htm` (page 6)
    - 4.3.12 Automatic Vehicle Location — `005_fsp4_0.htm` (page 6)
    - 4.3.13 Record Keeping — `005_fsp4_0.htm` (page 6)
    - 4.3.14 Emergency Temporary Traffic Control — `005_fsp4_0.htm` (page 6)
    - 4.3.15 Suggested Emergency Traffic Control Procedures — `005_fsp4_0.htm` (page 6)
    - 4.3.16 National Incident Management System / Incident Command System — `005_fsp4_0.htm` (page 6)
    - 4.3.17 Program Performance Monitoring — `005_fsp4_0.htm` (page 6)
  - 4.4 Modes of Operation — `005_fsp4_0.htm` (page 6)
    - 4.4.1 Disaster Preparedness — `005_fsp4_0.htm` (page 6)
    - 4.4.2 Planned Special Events — `005_fsp4_0.htm` (page 6)
  - 4.5 User Involvement, Interaction, Roles, and Responsibilities — `005_fsp4_0.htm` (page 6)
  - 4.6 Support Environment — `005_fsp4_0.htm` (page 6)
  - 4.7 Incremental Priorities — `005_fsp4_0.htm` (page 6)
- Chapter 5. Service Patrol Telephone Survey Results — `006_fsp5_0.htm` (page 7)
  - 5.1 Introduction — `006_fsp5_0.htm` (page 7)
  - 5.2 Program Initiation and Funding — `006_fsp5_0.htm` (page 7)
  - 5.3 Functions and Field Operating Characteristics — `006_fsp5_0.htm` (page 7)
  - 5.4 Benefits and Lessons Learned — `006_fsp5_0.htm` (page 7)
- Chapter 6. Glossary of Abbreviations and Terms — `007_fsp6_0.htm` (page 8)
- Chapter 7. Referenced Documentation — `008_fsp7_0.htm` (page 9)
  - 7.1 Interviews, Questionnaires, and Research — `008_fsp7_0.htm` (page 9)
  - 7.2 Service Patrol Ride-Along — `008_fsp7_0.htm` (page 9)
  - 7.3 Resources and Documentation — `008_fsp7_0.htm` (page 9)

**3. procedure_chunks**

- 152 chunks, 61,083 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract), page 3, `002_technical.htm`:

> This Handbook provides an overview of the Full-Function Service Patrol (FFSP) and describes desired program characteristics from the viewpoint of an agency that is responsible for funding, managing, and operating the services. Presented guidelines and rules of thumb illustrate operational characteristics, sponsorship, level of service, number of vehicles needed, vehicle types and equipment, patrol frequency, operator and manager training, and services provided. The primary audience for the Handbook comprises State department of transportation (DOT) decision-makers, managers, operators, and practitioners who are responsible for, or are considering, implementing an FFSP program as part of a strategy to reduce congestion.

**5. Usage in our runs**

- Returned by `search_procedures`: **9** times, in 9 question runs. By question: a7 (9).
- Cited in a final report: 0 times.

## 16. QC-LAWS-2009

**1. Document**

- doc_id: `QC-LAWS-2009`
- Title: Traffic Incident Management Quick Clearance Laws: A National Review of Best Practices
- Format: HTML; manifest: HTML
- Source: 9 HTML files: `000_index.htm`, `001_exec_summary.htm`, `002_introduction.htm`, `003_role_relevance.htm`, `004_move_over.htm`, `005_driv_removal.htm`, `006_auth_removal.htm`, `007_implementation.htm`, `008_references.htm`
- In the corpus: 9 files (pages 1–9, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 37 of 90; deeper headings not listed: 53.

- Traffic Incident Management Quick Clearance Laws: — `000_index.htm` (page 1)
  - Quality Assurance — `000_index.htm` (page 1)
  - Table of Contents — `000_index.htm` (page 1)
  - List of Figures — `000_index.htm` (page 1)
  - Executive Summary — `001_exec_summary.htm` (page 2)
    - Move Over Laws — `001_exec_summary.htm` (page 2)
    - Driver Removal Laws — `001_exec_summary.htm` (page 2)
    - Authority Removal Laws — `001_exec_summary.htm` (page 2)
  - Introduction — `002_introduction.htm` (page 3)
    - Report Purpose — `002_introduction.htm` (page 3)
    - Target Audience — `002_introduction.htm` (page 3)
    - Report Content and Organization — `002_introduction.htm` (page 3)
  - Role and Relevance of Quick Clearance Laws — `003_role_relevance.htm` (page 4)
    - Overview of Quick Clearance Programs — `003_role_relevance.htm` (page 4)
    - Role of Legislation in Quick Clearance Programs — `003_role_relevance.htm` (page 4)
    - Evolution of Quick Clearance Laws — `003_role_relevance.htm` (page 4)
  - Move Over Laws — `004_move_over.htm` (page 5)
    - Purpose and Intent — `004_move_over.htm` (page 5)
    - Model Language — `004_move_over.htm` (page 5)
    - Content Trends and Anomalies — `004_move_over.htm` (page 5)
    - Implementation Challenges and Resolutions — `004_move_over.htm` (page 5)
  - Driver Removal Laws — `005_driv_removal.htm` (page 6)
    - Purpose and Intent — `005_driv_removal.htm` (page 6)
    - Model Language — `005_driv_removal.htm` (page 6)
    - Content Trends and Anomalies — `005_driv_removal.htm` (page 6)
    - Implementation Challenges and Resolutions — `005_driv_removal.htm` (page 6)
  - Authority Removal Laws — `006_auth_removal.htm` (page 7)
    - Purpose and Intent — `006_auth_removal.htm` (page 7)
    - Model Language — `006_auth_removal.htm` (page 7)
    - Content Trends and Anomalies — `006_auth_removal.htm` (page 7)
    - Implementation Challenges and Resolutions — `006_auth_removal.htm` (page 7)
  - Implementation Strategies — `007_implementation.htm` (page 8)
    - Carefully Crafted Statutory Content and Language — `007_implementation.htm` (page 8)
    - Fostered Agency and Industry Partnerships — `007_implementation.htm` (page 8)
    - Synergy through Combined Quick Clearance Law Implementation — `007_implementation.htm` (page 8)
    - Interim Measures — `007_implementation.htm` (page 8)
  - References — `008_references.htm` (page 9)

**3. procedure_chunks**

- 91 chunks, 34,275 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); first 3 sentences, page 1, `000_index.htm`:

> Constituting "Quick Clearance Laws," three types of general legislation – Move Over, Driver Removal, and Authority Removal laws - support concurrent Quick Clearance operations intended to enhance motorist and responder safety, as well as reduce congestion and delay. Although a number of States currently have one or more of these laws in place, observed variability in the existence, wording, and coverage of Quick Clearance Laws challenges further implementation. The intent of this investigation was to better support Quick Clearance Law implementation efforts by better preparing States to respond to questions regarding the necessity of Quick Clearance legislation and identifying examples from existing State Move Over, Driver Removal, and Authority Removal legislation that serve to both support and challenge successful incident management operations.

**5. Usage in our runs**

- Returned by `search_procedures`: **21** times, in 13 question runs. By question: d3 (9), d6 (5), h8 (7).
- Cited in a final report: **5** times, in 5 reports. By question: d3 (3), d6 (2).
  Reports: `dev_runs_v1_4/run1/d3.json`, `dev_runs_v1_4/run2/d3.json`, `dev_runs_v1_4/run2/d6.json`, `dev_runs_v1_4/run3/d3.json`, `dev_runs_v1_4/run3/d6.json`.

## 17. TIM-PR-RES-2008

**1. Document**

- doc_id: `TIM-PR-RES-2008`
- Title: Traffic Incident Management Resource Management (Primer)
- Format: HTML; manifest: HTML
- Source: 12 HTML files: `000_default.htm`, `001_trd.htm`, `002_letter.htm`, `003_10.htm`, `004_20.htm`, `005_30.htm`, `006_40.htm`, `007_50.htm`, `008_60.htm`, `009_references.htm`, `010_appendix_a.htm`, `011_appendix_b.htm`
- In the corpus: 12 files (pages 1–12, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 38 of 95; deeper headings not listed: 57.

- TRAFFIC INCIDENT MANAGEMENT RESOURCE MANAGEMENT — `000_default.htm` (page 1)
  - Quality Assurance Statement — `001_trd.htm` (page 2)
  - Technical Report Documentation — `001_trd.htm` (page 2)
  - 1.0 INTRODUCTION — `003_10.htm` (page 4)
    - Purpose of This Document — `003_10.htm` (page 4)
    - Target Audience — `003_10.htm` (page 4)
    - Structure of this Guidebook — `003_10.htm` (page 4)
  - 2.0 THE MULTIDISCIPLINARY APPROACH IN TIM OPERATIONS — `004_20.htm` (page 5)
    - TIM Participants and Respective Roles — `004_20.htm` (page 5)
    - Multidisciplinary TIM Operations — `004_20.htm` (page 5)
    - Multidisciplinary TIM Training — `004_20.htm` (page 5)
    - Resulting Benefits — `004_20.htm` (page 5)
  - 3.0 THE MULTIDISCIPLINARY APPROACH IN TIM RESOURCE MANAGEMENT — `005_30.htm` (page 6)
    - Implementation Framework — `005_30.htm` (page 6)
    - Functional Examples — `005_30.htm` (page 6)
    - Motorist Assistance — `005_30.htm` (page 6)
    - Dispatch and Response — `005_30.htm` (page 6)
    - Scene Protection — `005_30.htm` (page 6)
    - Temporary Traffic Control — `005_30.htm` (page 6)
    - Detour Management — `005_30.htm` (page 6)
    - Firefighting — `005_30.htm` (page 6)
    - Minor Spill Mitigation and Cleanup — `005_30.htm` (page 6)
    - Crash Investigation — `005_30.htm` (page 6)
    - Victim Relocation — `005_30.htm` (page 6)
    - Vehicle and Debris Removal — `005_30.htm` (page 6)
  - 4.0 COMMON TIM RESOURCES, FUNCTIONS, AND COSTS — `006_40.htm` (page 7)
    - Personnel — `006_40.htm` (page 7)
    - Equipment and Technology — `006_40.htm` (page 7)
    - Supplies and Materials — `006_40.htm` (page 7)
  - 5.0 POTENTIAL EFFICIENCY IMPROVEMENTS AND ASSOCIATED COST SAVINGS — `007_50.htm` (page 8)
    - Observed Variability in TIM Resource Utilization and Costs — `007_50.htm` (page 8)
    - Observed TIM Resource Management Efficiency Improvements and Associated Cost Savings — `007_50.htm` (page 8)
  - 6.0 COMPANION COST-SHARE STRATEGIES — `008_60.htm` (page 9)
    - Cost-sharing Levels — `008_60.htm` (page 9)
    - Costs Shared and Borne by Each Agency — `008_60.htm` (page 9)
  - 7.0 REFERENCES AND SUGGESTED READING — `009_references.htm` (page 10)
  - APPENDIX A - INCIDENT SCENARIOS — `010_appendix_a.htm` (page 11)
  - APPENDIX B. - RESOURCE UTILIZATION AND COST SURVEY — `011_appendix_b.htm` (page 12)

**3. procedure_chunks**

- 128 chunks, 49,633 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); first 3 sentences, page 2, `001_trd.htm`:

> The necessity of a multi-disciplinary approach – involving law enforcement, fire and rescue, transportation, towing and recovery, and others – has been well-recognized and integrated into incident management operations. This same multi-disciplinary approach has not been as widely extended to the area of resource management. Under a multidisciplinary approach, efficient and effective TIM resource management relies upon the utilization of: (1) appropriate personnel who are best qualified (i.e., capable but not over-qualified) for the various tasks; (2) appropriate equipment by function (i.e., use of the least costly equipment capable of performing the function); and (3) appropriate technology capable of supporting various on-site resource tasks, as well as a reduction in overall resources required through reduced redundancy across disciplines.

**5. Usage in our runs**

- Returned by `search_procedures`: **7** times, in 7 question runs. By question: h8 (7).
- Cited in a final report: 0 times.

## 18. TIM-INTRO-2022

**1. Document**

- doc_id: `TIM-INTRO-2022`
- Title: Introduction to Traffic Incident Management (fact sheet)
- Format: PDF (`TIM-INTRO-2022.pdf`); manifest: PDF
- Source: 2 PDF pages
- In the corpus: 2 pages: 1–2

**2. Headings**

From the PDF outline: 6 entries, 6 pointing to pages in the corpus, 6 of them headings found in the extracted text. Levels shown: 1; headings listed: 6; deeper headings not listed: 0.

- A COORDINATED APPROACH — p. 1
- POSITIVE RETURN ON INVESTMENT — p. 1
- AN EVOLVING PRACTICE — p. 2
- HELP ADVANCE TIM IN YOUR REGION — p. 2
- RESOURCES — p. 2
- REFERENCES — p. 2

**3. procedure_chunks**

- 4 chunks, 1,295 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

No statement of purpose or abstract in the extracted text; the only "This document is intended…" sentence is the legal notice on page 2. Opening text, for orientation only (p. 1):

> Traffic Incident Management, or TIM, offers coordinated strategies to detect, respond to, and clear traffic incidents. TIM programs increase traveler and responder safety. They also improve travel reliability, air quality, energy use, and commerce on all roadways.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 19. EDC6-CAD-2022

**1. Document**

- doc_id: `EDC6-CAD-2022`
- Title: EDC-6 TIM CAD Integration Factsheet
- Format: PDF (`EDC6-CAD-2022.pdf`); manifest: PDF
- Source: 2 PDF pages
- In the corpus: 2 pages: 1–2

**2. Headings**

No outline (the PDF outline is empty). Pages in the corpus: 1–2.

**3. procedure_chunks**

- 3 chunks, 1,105 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

No statement of purpose or abstract in the extracted text. Opening text, for orientation only (p. 1):

> Public safety agencies, like law enforcement, use Computer-Aided Dispatch (CAD) systems to catalog and coordinate activities. This makes CAD one of the richest sources of real-time incident data, since most road incidents are initially detected through 9-1-1 calls. Timely sharing of this valuable information between public safety and transportation agencies enhances coordination of resources to clear roadways, improve safety, and relieve congestion.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 20. TIM-FSI-2010

**1. Document**

- doc_id: `TIM-FSI-2010`
- Title: FHWA Focus States Initiative: TIM Performance Measures Final Report
- Format: HTML; manifest: HTML
- Source: 8 HTML files: `000_index.htm`, `001_tech.htm`, `002_sec1.htm`, `003_sec2.htm`, `004_sec3.htm`, `005_sec4.htm`, `006_appa.htm`, `007_appb.htm`
- In the corpus: 8 files (pages 1–8, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 25 of 25; deeper headings not listed: 0.

- Federal Highway Administration Focus States Initiative: Traffic Incident Management Performance Measures Final Report — `000_index.htm` (page 1)
  - Notice — `000_index.htm` (page 1)
  - Table of Contents — `000_index.htm` (page 1)
  - List of Tables — `000_index.htm` (page 1)
  - List of Abbreviations — `000_index.htm` (page 1)
  - Technical Report Documentation Page — `001_tech.htm` (page 2)
  - Introduction — `002_sec1.htm` (page 3)
  - Footnotes — `002_sec1.htm` (page 3)
  - Focus States Initiative Overview — `003_sec2.htm` (page 4)
  - Footnotes — `003_sec2.htm` (page 4)
  - Focus States Initiative - Lessons Learned — `004_sec3.htm` (page 5)
    - Institutional Issues and Challenges — `004_sec3.htm` (page 5)
    - Technical Integration and Data Exchange — `004_sec3.htm` (page 5)
  - TIM Performance Measurement - Next Steps — `005_sec4.htm` (page 6)
    - Capitalize on Demonstrated TIM PM FSI Successes — `005_sec4.htm` (page 6)
    - TIM Outreach Strategy Plan — `005_sec4.htm` (page 6)
  - Footnotes — `005_sec4.htm` (page 6)
  - Appendix A: Traffic Incident Management Performance Measurement Presentation — `006_appa.htm` (page 7)
  - Appendix B: TIM Performance Measurement Outreach Fact Sheet — `007_appb.htm` (page 8)
- Traffic Incident Management (TIM) Performance Measurement — `007_appb.htm` (page 8)
  - FHWA's Traffic Incident Management Program-Level Performance Measurement — `007_appb.htm` (page 8)
  - Focus State TIM Performance Measurement Accomplishments — `007_appb.htm` (page 8)
  - Getting Started with TIM Performance Measurement — `007_appb.htm` (page 8)
  - Steps to Success — `007_appb.htm` (page 8)
  - Want to Know More? — `007_appb.htm` (page 8)

**3. procedure_chunks**

- 27 chunks, 10,898 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); sentence 1, then sentences 2-3 of the paragraph after the list of measures, page 2, `001_tech.htm`:

> The Traffic Incident Management Performance Measures Focus States Initiative (TIM PM FSI) involves 11 States that have defined three traffic incident performance measures (PM) and conducted field tests of two of these measures. … The FSI represents the first effort by multiple States to measure TIM performance using common performance metrics. The results of the FSI demonstrated that TIM performance measurement is institutionally and technically viable.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 21. TMC-OPS-HB

**1. Document**

- doc_id: `TMC-OPS-HB`
- Title: Handbook for Developing a TMC Operations Manual
- Format: PDF (`TMC-OPS-HB.pdf`); manifest: PDF
- Source: 198 PDF pages
- In the corpus: 194 pages: 1–35, 37–163, 165–183, 185–197
- Not in the corpus: 36, 164, 184, 198

**2. Headings**

From the PDF outline: 318 entries, 318 pointing to pages in the corpus, 317 of them headings found in the extracted text. Levels shown: 1, 2, 3; headings listed: 238; deeper headings not listed: 79.
Outline entries on corpus pages whose title is not in the extracted text (not listed): "1.1." (p. 27).

- 1\. INTRODUCTION — p. 13
  - 1.1. Purpose — p. 13
  - 1.2. Intended Audience — p. 14
    - 1.2.1. Institutional Perspective — p. 14
    - 1.2.2. Staffing Perspective — p. 15
    - 1.2.3. Role in the Life Cycle of a Project — p. 17
  - 1.3. How was the Handbook Developed? — p. 19
  - 1.4. Overview of Handbook Content — p. 19
  - 1.5. Organization of the Handbook — p. 20
  - 1.6. How to Use the Handbook — p. 21
  - 1.7. State-of-the-Practice — p. 25
  - 1.8. Resources — p. 26
  - 1.9. Notes and References — p. 27
- 2\. OVERVIEW OF TRAFFIC MANAGEMENT CENTERS — p. 29
  - 2.1. Introduction — p. 29
  - 2.2. TMC Operations — p. 29
  - 2.3. Institutional Considerations — p. 32
  - 2.4. Relationship to Other Manuals, Policies, and Procedures — p. 32
- 3\. WHY DEVELOP A TMC OPERATIONS MANUAL? — p. 37
  - 3.1. Introduction — p. 37
    - 3.1.1. Chapter Purpose and Key Issues — p. 37
    - 3.1.2. Relationship to Handbook Document — p. 38
  - 3.2. Challenges in Developing and Sustaining TMC Operations — p. 38
    - 3.2.1. Moving from a Design/Construct to an Operate/Maintain Regime — p. 39
    - 3.2.2. Emphasis on Performance Monitoring and Customer Service — p. 39
    - 3.2.3. Planning for Operations — p. 40
    - 3.2.4. Existence of Multiple Stakeholders — p. 41
    - 3.2.5. Resource Constraints — p. 42
    - 3.2.6. Personnel Recruitment, Retention, and Training — p. 43
    - 3.2.7. Technology Evolution and Integration — p. 44
    - 3.2.8. System Failures and False Alarms — p. 44
  - 3.3. Why Develop a TMC Operations Manual? — p. 45
    - 3.3.1. Formalized and Documented Operational Procedures — p. 46
    - 3.3.2. Formalized and Documented System Maintenance, Monitoring, and Security Procedures — p. 47
    - 3.3.3. Formalized and Documented Data Collection, Analysis, and Warehousing — p. 49
  - 3.4. Key Issues in Developing an Operations Manual — p. 50
    - 3.4.1. TMC Operations Manual Development — p. 50
    - 3.4.2. TMC Operations Manual Content — p. 51
    - 3.4.3. TMC Operations Manual Maintenance — p. 51
  - 3.5. Concept of Operations and Requirements for an Operations Manual — p. 52
    - 3.5.1. What is a Concept of Operations? — p. 53
    - 3.5.2. Using a TMC Concept of Operations Framework to Develop a TMC Operations Manual — p. 55
  - 3.6. Successful Practices — p. 72
    - 3.6.1. Using a TMC Concept of Operations Framework to Develop a TMC Operations Manual — p. 72
    - 3.6.2. Using a TMC Operations Manual to Support Operational Procedures — p. 72
    - 3.6.3. Using a TMC Operations Manual to Support System Maintenance Procedures — p. 78
    - 3.6.4. Using a TMC Operations Manual to Support Data Collection, Analysis, and Warehousing Procedures — p. 79
- 4\. GETTING STARTED — p. 81
  - 4.1. Introduction — p. 81
    - 4.1.1. Chapter Purpose and Key Issues — p. 81
    - 4.1.2. Relationship to Handbook Document — p. 81
  - 4.2. Operations Manual Implementation under Various Management Structures — p. 81
    - 4.2.1. Business Model Perspective Introduction — p. 81
  - 4.3. Geographic Area Covered — p. 82
    - 4.3.1. Single Jurisdiction Management — p. 82
    - 4.3.2. Multiple Jurisdictions Management Structure — p. 83
    - 4.3.3. Regional or District Management Structure — p. 85
    - 4.3.4. Statewide Traffic Management Structure — p. 87
  - 4.4. Number and Type of Agencies Involved — p. 88
    - 4.4.1. Single Agency Management Structure — p. 88
    - 4.4.2. Multiple Transportation Agency Management Structure — p. 89
    - 4.4.3. Multiple Agency and Disciplines Structure — p. 90
  - 4.5. Operating Mechanisms — p. 92
    - 4.5.1. Public Agency Staffed and Operated Management Structure — p. 92
    - 4.5.2. Contract Operation Management Structure — p. 93
  - 4.6. Getting Ready — p. 94
  - 4.7. Notes and References — p. 96
- 5\. TMC OPERATIONS MANUAL COMPONENTS — p. 97
  - 5.1. Introduction — p. 97
    - 5.1.1. Chapter Purpose and Key Issues — p. 97
    - 5.1.2. Relationship to Handbook Document — p. 97
  - 5.2. Inventory — p. 99
    - 5.2.1. Area of coverage — p. 99
    - 5.2.2. Functions — p. 100
    - 5.2.3. Services Provided — p. 101
    - 5.2.4. Field Located Traffic Control Devices — p. 101
    - 5.2.5. Highway Construction Plans — p. 101
    - 5.2.6. TMC Components — p. 102
    - 5.2.7. Stakeholders — p. 102
  - 5.3. Daily Operations — p. 103
    - 5.3.1. Emergency and Other Contact Numbers — p. 103
    - 5.3.2. TMC Emergency Plan — p. 104
    - 5.3.3. General Policies — p. 106
    - 5.3.4. General System Operation — p. 110
    - 5.3.5. Malfunction Response — p. 111
  - 5.4. Operational Concepts – Freeway Management Systems — p. 112
    - 5.4.1. Goals of the Traffic Management System — p. 112
    - 5.4.2. Interagency and Interjurisdictional Coordination — p. 112
    - 5.4.3. Traffic Monitoring — p. 113
    - 5.4.4. Traffic Response — p. 113
    - 5.4.5. Field Devices – Freeway Systems — p. 114
  - 5.5. Control System Operation Procedures – Freeway Management Systems — p. 115
    - 5.5.1. System Start-Up Procedures — p. 115
    - 5.5.2. System Shut Down Procedures — p. 115
    - 5.5.3. Operator Interface — p. 115
    - 5.5.4. Incident Management Procedures — p. 116
  - 5.6. Operational Concepts – Traffic Signal Management Systems — p. 116
    - 5.6.1. Goals of the Traffic Signal Management System — p. 116
    - 5.6.2. Interagency and Interjurisdictional Coordination — p. 117
    - 5.6.3. Control Area — p. 117
    - 5.6.4. Traffic Signal Operations — p. 118
    - 5.6.5. Agency Responsibilities in Developing Signal Timing — p. 118
    - 5.6.6. Field Devices Traffic Signal Systems — p. 118
  - 5.7. Control System Operation Procedures – Traffic Signals — p. 119
    - 5.7.1. System Start-Up Procedures — p. 119
    - 5.7.2. System Shut Down Procedures — p. 119
    - 5.7.3. Operator Interface — p. 119
    - 5.7.4. Incident Management Procedures — p. 119
  - 5.8. TMC Maintenance Procedures — p. 120
    - 5.8.1. Routine Maintenance — p. 120
    - 5.8.2. Preventative Maintenance — p. 120
    - 5.8.3. Spare/Backup Equipment — p. 121
    - 5.8.4. Emergency — p. 121
    - 5.8.5. Agency Maintenance — p. 121
    - 5.8.6. Contract Maintenance — p. 121
  - 5.9. System Operations Logs — p. 122
    - 5.9.1. Incidents and Events — p. 122
    - 5.9.2. Operations — p. 122
    - 5.9.3. Maintenance — p. 122
    - 5.9.4. Citizen Requests — p. 123
  - 5.10. System Reports — p. 123
  - 5.11. Traffic Data Collection and Storage — p. 123
  - 5.12. Risk Management — p. 124
  - 5.13. System Documentation — p. 124
  - 5.14. Organizational Setting — p. 124
    - 5.14.1. Service Providers and Stakeholders — p. 124
    - 5.14.2. Agreements, Contracts, and Memoranda of Understanding — p. 125
    - 5.14.3. Advisory Functions of Other Related Organizations — p. 126
  - 5.15. Organizational Representation within the TMC — p. 126
    - 5.15.1. Potential Agencies in TMC — p. 126
    - 5.15.2. Operating Agreements — p. 126
    - 5.15.3. Roles and Responsibilities — p. 127
  - 5.16. Performance Monitoring — p. 127
    - 5.16.1. Challenges and Benefits — p. 128
    - 5.16.2. Performance Measures — p. 129
    - 5.16.3. Keys to a Successful Program — p. 129
    - 5.16.4. Other Aspects of Performance Measurement — p. 130
- 6\. DEVELOPING AND UPDATING  A TMC OPERATIONS MANUAL — p. 131
  - 6.1. Introduction — p. 131
    - 6.1.1. Chapter Purpose and Key Issues — p. 131
    - 6.1.2. Relationship to Handbook Document — p. 132
  - 6.2. Creating a TMC Operations Manual from Scratch — p. 132
  - 6.3. Updating an Existing Operations Manual — p. 134
  - 6.4. Dealing with Urban and Rural Characteristics — p. 136
  - 6.5. Dealing with TMC Complexity and Maturity — p. 137
  - 6.6. The Performance Measurement Process — p. 137
    - 6.6.1. Challenges of Performance Measurement — p. 139
    - 6.6.2. Benefits of Performance Measurement — p. 140
    - 6.6.3. Understanding the Process — p. 141
  - 6.7. Types of Performance Measures — p. 145
    - 6.7.1. What Makes A Good Measure? — p. 145
    - 6.7.2. Input and Output Classification — p. 146
    - 6.7.3. Goal-Based Classification — p. 147
    - 6.7.4. Keys to a Successful Program — p. 147
    - 6.7.5. Examples of Performance Measures — p. 148
    - 6.7.6. Recommended Performance Measures — p. 150
    - 6.7.7. Performance Measures for the Rural Environment — p. 152
  - 6.8. Establishing Performance Measurement Thresholds — p. 153
  - 6.9. Data for Performance Measurement — p. 154
    - 6.9.1. Methods of Collecting Data — p. 156
    - 6.9.2. Other Data Issues — p. 156
  - 6.10. Presenting and Reporting Performance Data — p. 157
    - 6.10.1. Common Presentation Pitfalls — p. 159
    - 6.10.2. Methods of Presenting Data — p. 159
  - 6.11. References — p. 160
- 7\. TMC OPERATIONS MANUAL CASE STUDIES — p. 165
  - 7.1. Introduction — p. 165
  - 7.2. Northern Virginia Smart Traffic Center Case Study — p. 165
    - 7.2.1. Contents of Manual — p. 166
    - 7.2.2. Overview of Manual Effectiveness — p. 171
    - 7.2.3. Summary — p. 172
    - 7.2.4. Conclusions — p. 173
  - 7.3. Orlando TMC Case Study — p. 174
    - 7.3.1. Contents of Manual — p. 175
    - 7.3.2. Overview of Manual Effectiveness — p. 180
    - 7.3.3. Summary — p. 181
    - 7.3.4. Conclusions — p. 182
- 8\. TMC MANUAL CHECKLIST — p. 185
  - 8.1. Introduction — p. 185
    - 8.1.1. Chapter Purpose and Key Issues — p. 185
    - 8.1.2. Relationship to Handbook Document — p. 185
  - 8.2. Daily Operations (Section 5.3) — p. 185
    - 8.2.1. Emergency and Other Contact Numbers (Section 5.3.1) — p. 185
    - 8.2.2. TMC Emergency Plan (Section 5.3.2) — p. 185
    - 8.2.3. General Policies (Section 5.3.3) — p. 186
    - 8.2.4. General System Operation (Section 5.3.4) — p. 187
  - 8.3. Operational Concepts – Freeway Management Systems (Section 5.4) — p. 188
    - 8.3.1. Goals of the Traffic Management System (Section 5.4.1) — p. 188
    - 8.3.2. Interagency and Interjurisdictional Coordination  (Section 5.4.2) — p. 188
    - 8.3.3. Malfunction Response (Section 5.4.3) — p. 188
    - 8.3.4. Traffic Monitoring (Section 5.4.4) — p. 188
    - 8.3.5. Traffic Response (Section 5.4.5) — p. 189
    - 8.3.6. Field Devices – Freeway Systems (Section 5.4.6) — p. 189
  - 8.4. Control System Operation Procedures – Freeway Management Systems (Section 5.5) — p. 190
    - 8.4.1. System Start-Up Procedures (Section 5.5.1) — p. 190
    - 8.4.2. System Shut Down Procedures (Section 5.5.2) — p. 190
    - 8.4.3. Operator Interface (Section 5.5.3) — p. 190
    - 8.4.4. Incident Management Procedures (Section 5.5.4) — p. 190
  - 8.5. Operational Concepts – Traffic Signal Management Systems  (Section 5.6) — p. 190
    - 8.5.1. Goals of the Traffic Signal Management System (Section 5.6.1) — p. 190
    - 8.5.2. Interagency and Interjurisdictional Coordination  (Section 5.6.2) — p. 191
    - 8.5.3. Control Area (Section 5.6.3) — p. 191
    - 8.5.4. Traffic Signal Operations (Section 5.6.4) — p. 191
    - 8.5.5. Agency Responsibilities in Developing Signal Timing (Section 5.6.5) — p. 191
    - 8.5.6. Field Devices Traffic Signal Systems (Section 5.6.6) — p. 191
  - 8.6. Control System Operation Procedures – Traffic Signals (Section 5.7) — p. 191
    - 8.6.1. System Start-Up Procedures (Section 5.7.1) — p. 191
    - 8.6.2. System Shut Down Procedures (Section 5.7.2) — p. 191
    - 8.6.3. Operator Interface (Section 5.7.3) — p. 191
    - 8.6.4. Incident Management Procedures (Section 5.7.4) — p. 192
  - 8.7. TMC Maintenance Procedures (Section 5.8) — p. 192
    - 8.7.1. Routine Maintenance (Section 5.8.1) — p. 192
    - 8.7.2. Preventative Maintenance (Section 5.8.2) — p. 192
    - 8.7.3. Spare/Backup Equipment (Section 5.8.3) — p. 192
    - 8.7.4. Emergency (Section 5.8.4) — p. 192
    - 8.7.5. Agency Maintenance (Section 5.8.5) — p. 192
    - 8.7.6. Contract Maintenance (Section 5.8.6) — p. 192
  - 8.8. System Operations Logs (Section 5.9) — p. 193
    - 8.8.1. Incidents and Events (Section 5.9.1) — p. 193
    - 8.8.2. Operations (Section 5.9.2) — p. 193
    - 8.8.3. Maintenance (Section 5.9.3) — p. 193
    - 8.8.4. Citizen Requests (Section 5.9.4) — p. 193
  - 8.9. System Reports (Section 5.10) — p. 193
  - 8.10. Traffic Data Collection and Storage (Section 5.11) — p. 193
  - 8.11. Risk Management (Section 5.12) — p. 193
  - 8.12. System Documentation (Section 5.13) — p. 193
  - 8.13. The Organizational Setting (Section 5.14) — p. 193
    - 8.13.1. Service Providers and Stakeholders (Section 5.14.1) — p. 193
    - 8.13.2. Agreements, Contracts, and Memoranda of Understanding (Section 5.14.2) — p. 194
    - 8.13.3. Advisory Functions of Related Organizations (Section 5.14.3) — p. 194
  - 8.14. Organizational Representation within the TMC (Section 5.15) — p. 194
    - 8.14.1. Potential Agencies in TMC (Section 5.15.1) — p. 194
    - 8.14.2. Operating Agreements (Section 5.15.2) — p. 194
    - 8.14.3. Roles and Responsibilities (Section 5.15.3) — p. 194
  - 8.15. Performance Monitoring (Section 5.16) — p. 194
    - 8.15.1. Performance Measures (Section 5.16.2) — p. 194
    - 8.15.2. Other Aspects of Performance Measurement (Section 5.16.4) — p. 194
  - 8.16. Summary of Life Cycle Timing and Resources — p. 194

**3. procedure_chunks**

- 200 chunks, 80,052 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); first 3 sentences, p. 5:

> This Handbook for Developing a Transportation Management Center (TMC) Operations Manual describes the development of a TMC Operations Manual in the context of the integrated, interdependent world of ITS systems. It describes why operations manuals are important; it identifies the activities and participants needed to produce and update a TMC Manual; and it provides a checklist of topics that can jump start the development of a TMC Manual. This Handbook is a resource for individuals who are responsible for or involved in managing, developing, implementing, operating, maintaining, or supporting a transportation management system.

**5. Usage in our runs**

- Returned by `search_procedures`: **3** times, in 2 question runs. By question: a2 (1), d4 (2).
- Cited in a final report: 0 times.

## 22. FMOH-CH10

**1. Document**

- doc_id: `FMOH-CH10`
- Title: Freeway Management and Operations Handbook, Chapter 10: Traffic Incident Management
- Format: HTML; manifest: HTML
- Source: 1 HTML files: `000_chapter10.htm`
- In the corpus: 1 files (pages 1–1, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h2–h4; headings listed: 19 of 21; deeper headings not listed: 2.

- Chapter 10 – Traffic Incident — `000_chapter10.htm` (page 1)
  - 10.1 Introduction — `000_chapter10.htm` (page 1)
    - 10.1.1 Purpose of Chapter — `000_chapter10.htm` (page 1)
    - 10.1.2 Relationship to Other Freeway Management Activities — `000_chapter10.htm` (page 1)
  - 10.2 Current Practices, Methods, Strategies, and Technologies — `000_chapter10.htm` (page 1)
    - 10.2.1 Overview — `000_chapter10.htm` (page 1)
    - 10.2.2 Benefits — `000_chapter10.htm` (page 1)
    - 10.2.3 Key Considerations During Freeway Management Program Development — `000_chapter10.htm` (page 1)
    - 10.2.4 Relationship to National ITS Architecture — `000_chapter10.htm` (page 1)
    - 10.2.5 Technologies and Strategies — `000_chapter10.htm` (page 1)
    - 10.2.6 Emerging Trends — `000_chapter10.htm` (page 1)
  - 10.3 Implementation and Operational Considerations — `000_chapter10.htm` (page 1)
    - People — `000_chapter10.htm` (page 1)
    - Practices — `000_chapter10.htm` (page 1)
    - Infrastructure — `000_chapter10.htm` (page 1)
  - 10.4 Examples — `000_chapter10.htm` (page 1)
    - 10.4.1 Chicago, Illinois Service Patrol — `000_chapter10.htm` (page 1)
    - 10.4.2 Washington State Department of Transportation (WSDOT) Documentation — `000_chapter10.htm` (page 1)
  - 10.5 References — `000_chapter10.htm` (page 1)

**3. procedure_chunks**

- 21 chunks, 8,851 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose (section 10.1.1 Purpose of Chapter), page 1, `000_chapter10.htm`:

> The Traffic Incident Management Handbook (Reference 1) treats traffic incident management in depth and is considered the primary reference on the subject. This chapter summarizes that reference, highlighting the essential elements of an effective traffic incident management program.

**5. Usage in our runs**

- Returned by `search_procedures`: **20** times, in 15 question runs. By question: a1 (7), a2 (12), h1 (1).
- Cited in a final report: **5** times, in 5 reports. By question: a1 (1), a2 (4).
  Reports: `dev_runs_v1_1/a2.json`, `dev_runs_v1_2/run1/a2.json`, `dev_runs_v1_3/run2/a1.json`, `dev_runs_v1_3/run3/a2.json`, `dev_runs_v1_4/run1/a2.json`.

## 23. NUG-2007

**1. Document**

- doc_id: `NUG-2007`
- Title: National Unified Goal for Traffic Incident Management
- Format: PDF (`NUG-2007.pdf`); manifest: PDF
- Source: 2 PDF pages
- In the corpus: 2 pages: 1–2

**2. Headings**

No outline (the PDF has no outline). Pages in the corpus: 1–2.

**3. procedure_chunks**

- 4 chunks, 1,184 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose ("COMMITMENT STATEMENT", then the first sentence under "HOW WILL THE GOAL BE ACHIEVED?"; "Unifi ed" and "Traffi c" are ligature splits in the extracted text), p. 1:

> The NTIMC is committed to working together to promote, develop, and sustain multidisciplinary, multijurisdictional Traffi c Incident Management (TIM) programs to achieve enhanced responder safety; safe, quick traffi c incident clearance; and more prompt, reliable, interoperable communications. … NTIMC will achieve the three major objectives of the National Unifi ed Goal through 18 strategies.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 24. USFA-FA323

**1. Document**

- doc_id: `USFA-FA323`
- Title: Emergency Vehicle Visibility and Conspicuity Study
- Format: PDF (`USFA-FA323.pdf`); manifest: PDF 2.18 MB
- Source: 45 PDF pages
- In the corpus: 41 pages: 1–41
- Not in the corpus: 42–45

**2. Headings**

From the PDF outline: 17 entries, 15 pointing to pages in the corpus, 14 of them headings found in the extracted text. Levels shown: 1; headings listed: 14; deeper headings not listed: 0.
Outline entries on corpus pages whose title is not in the extracted text (not listed): "Table of Contents" (p. 5).

- Preface — p. 3
- Index of Tables and Figures — p. 6
- Executive Summary — p. 7
- Introduction — p. 9
- Methodology — p. 9
- Background — p. 11
- Science Overview — p. 13
- International Best Practices — p. 16
- U.S. Emergency Vehicle Standards — p. 17
- Findings — p. 20
- Opportunities — p. 25
- Conclusion — p. 28
- References — p. 29
- Appendix A — p. 40

**3. procedure_chunks**

- 50 chunks, 21,291 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose (Executive Summary), p. 7:

> This report, produced in partnership between the U.S. Fire Administration (USFA) and the International Fire Service Training Association (IFSTA), with support from the U.S. Department of Justice (DOJ), National Institute of Justice (NIJ), analyzes emergency vehicle visibility and conspicuity with an eye toward expanding efforts in these areas to improve vehicle and roadway operations safety for all emergency responders. Emphasis in this report is placed on passive visibility/conspicuity treatments; additional studies are underway on active technologies such as emergency vehicle warning lighting systems.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 25. TSM-CH8-2026

**1. Document**

- doc_id: `TSM-CH8-2026`
- Title: Traffic Signs Manual Chapter 8 (2026 edition)
- Format: PDF (`TSM-CH8-2026.pdf`); manifest: PDF, 611 pages, 22.2 MB
- Source: 611 PDF pages
- In the corpus: 54 pages: 24, 26–27, 29–30, 41, 84, 104–105, 112, 125–133, 135, 141, 154, 191, 204, 253, 266, 273, 375–386, 388, 405, 409, 418, 428, 434, 450–452, 467, 477, 516, 534, 541–542
- Not in the corpus: the other 557 pages

**2. Headings**

From the PDF outline: 460 entries, 78 pointing to pages in the corpus, 78 of them headings found in the extracted text. Levels shown: 2, 3, 4; headings listed: 78; deeper headings not listed: 0.

  - 2.4 Principles of emergency traffic management design — p. 24
  - 2.5 Health and safety issues — p. 24
  - 2.6 Reporting of incidents — p. 26
  - 2.7 Risk sharing — p. 27
  - 2.10 Emergency services — p. 29
  - 2.11 Statutory undertakers — p. 30
  - 2.12 Documentation — p. 30
  - 2.13 Designer training and worker competence — p. 30
  - 3.10 Trials and innovations — p. 41
  - 4.23 Rotating reflector delineators — p. 105
  - 4.24 Diversions/road closures — p. 105
  - 4.33 Cyclists and equestrians — p. 125
  - 4.34 Free vehicle recovery facilities — p. 125
    - Liaison and planning issues for free vehicle recovery facilities — p. 127
    - Monitoring the site for free vehicle recovery facilities — p. 127
    - Level of service for free vehicle recovery facilities — p. 128
    - Location of dedicated recovery services — p. 128
    - Vehicles and equipment for free vehicle recovery facilities — p. 130
    - Other vehicle recovery provision — p. 131
  - 4.35 Emergency access — p. 132
  - 4.36 Emergency route — p. 132
  - 4.37 Surveillance/use of CCTV — p. 133
  - 4.38 Incident and accident management systems — p. 133
  - 4.40 Matrix signals — p. 135
  - 4.41 Publicity — p. 135
  - 4.42 Temporary lighting — p. 135
- 5 SIGNING PRINCIPLES — p. 154
  - 5.1 Introduction — p. 154
  - 5.2 Signing considerations — p. 154
    - Vehicle recovery — p. 191
  - 5.13 Informatory signs — p. 191
    - General principles — p. 191
    - Emergency vehicles — p. 204
    - Level crossings — p. 204
    - Temporary parking restrictions — p. 204
    - Railway level crossing light failure — p. 253
    - Emergency works near railway level crossings — p. 253
  - 6.18 Works near tramways — p. 253
  - 6.19 Emergency access through works — p. 253
  - 7.7 Emergency access through the works — p. 266
  - 7.8 Tapers — p. 266
  - 7.13 Wider carriageways on motorways — p. 273
- 8 EMERGENCY TRAFFIC MANAGEMENT — p. 375
  - 8.1 Emergencies — p. 375
  - 8.2 General principles of emergency traffic management — p. 376
  - 8.3 Training — p. 378
  - 8.4 Duration of the incident — p. 378
  - 8.5 Initial response — p. 378
  - 8.6 Deployment of emergency traffic management — p. 379
    - Coning and signing — p. 380
  - 8.7 Advance signing — p. 383
  - 8.8 Use of variable message signs — p. 385
  - 8.9 Removal of emergency traffic management — p. 385
  - 8.10 Use of vehicles at incidents — p. 386
  - 8.11 Rolling road blocks — p. 388
  - 8.12 Summary checklist for emergency traffic management — p. 388
  - 9.14 Emergency vehicles — p. 405
  - 9.15 Publicity — p. 405
  - 10.5 Mobile lane closures and matrix signals — p. 409
  - 10.6 Vehicles — p. 409
  - 10.15 Working through junctions with a hard shoulder — p. 418
    - Plan MLC4: Mobile Lane Closure of two nearside traffic lanes (lanes 1 and 2) with and without a hard shoulder, working on foot — p. 428
- 11 MOBILE CARRIAGEWAY CLOSURES — p. 434
  - 11.1 Background — p. 434
  - 11.2 Definitions — p. 434
  - 11.14 Working window — p. 450
  - 11.15 Removing the closure — p. 450
  - 11.16 Role of the monitor vehicle — p. 451
  - 11.17 Breach of the closure/passage of emergency vehicles — p. 451
  - 11.18 Junctions — p. 451
  - 11.19 Dealing with a lane drop/lane gain — p. 452
  - 11.20 Role of the control centre — p. 452
  - 11.21 Communication failure — p. 452
  - 11.22 Other works/weather conditions — p. 452
  - 12.9 Inspection stops — p. 477
- APPENDIX A4 SIGNS PRESCRIBED BY SCHEDULE 13 PART 9 — p. 541
  - Overview and use of signs to S13-9 — p. 541
  - The design of signs to S13-9 — p. 542

**3. procedure_chunks**

- 99 chunks, 37,071 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of scope of Section 8 (paragraph 8.1.1); no statement of purpose of the whole document is on the pages in the corpus, p. 375:

> 8.1.1. This section gives guidance and considerations for the use of Emergency Traffic Management (ETM) applicable to all roads on the highway network. If an emergency occurs within an area subject to works, the contractor is legally responsible for the management of any incidents while maintaining the safety of the works and any associated signing.

**5. Usage in our runs**

- Returned by `search_procedures`: **2** times, in 2 question runs. By question: a7 (2).
- Cited in a final report: 0 times.

## 26. EU-886-2013

**1. Document**

- doc_id: `EU-886-2013`
- Title: Commission Delegated Regulation (EU) No 886/2013
- Format: PDF (`CELEX_32013R0886_EN_TXT.pdf`); manifest: PDF, 5 pages
- Source: 5 PDF pages
- In the corpus: 5 pages: 1–5

**2. Headings**

From the PDF outline: 1 entries, 1 pointing to pages in the corpus, 0 of them headings found in the extracted text. Levels shown: none; headings listed: 0; deeper headings not listed: 0.
Outline entries on corpus pages whose title is not in the extracted text (not listed): "Commission Delegated Regulation (EU) No 886/2013 of 15 May 2013 supplementing Directive 2010/40/EU of the European Parliament and of the Council with regard to data and procedures for the provision, where possible, of road safety-related minimum universal traffic information free of charge to users (Text with EEA relevance)" (p. 1).

No outline heading of this document is in the extracted text.

**3. procedure_chunks**

- 11 chunks, 4,610 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose (Article 1, Subject matter and scope), p. 2:

> This Regulation establishes the specifications necessary to ensure compatibility, interoperability and continuity for the deployment and operational use of data and procedures for the provision, where possible, of road safety-related minimum universal traffic information free of charge to users on a Union level in accordance with Directive 2010/40/EU. It shall apply to the provision of road safety-related minimum universal traffic information services on the trans-European road network.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 27. TIM-PR-WZ-2008

**1. Document**

- doc_id: `TIM-PR-WZ-2008`
- Title: Traffic Incident Management in Construction and Maintenance Work Zones (Primer)
- Format: HTML; manifest: HTML
- Source: 10 HTML files: `000_default.htm`, `001_trd.htm`, `002_letter.htm`, `003_10.htm`, `004_20.htm`, `005_30.htm`, `006_40.htm`, `007_50.htm`, `008_60.htm`, `009_references.htm`
- In the corpus: 10 files (pages 1–10, in this order)

**2. Headings**

From the `#` headings of the extracted text. Levels shown: h1–h3; headings listed: 40 of 58; deeper headings not listed: 18.

- TRAFFIC INCIDENT MANAGEMENT IN CONSTRUCTION AND MAINTENANCE WORK ZONES — `000_default.htm` (page 1)
  - Quality Assurance Statement — `001_trd.htm` (page 2)
  - Technical Report Documentation — `001_trd.htm` (page 2)
  - 1.0 INTRODUCTION — `003_10.htm` (page 4)
    - Purpose of This Document — `003_10.htm` (page 4)
    - Target Audience — `003_10.htm` (page 4)
    - Structure of This Guidebook — `003_10.htm` (page 4)
  - 2.0 TRANSPORTATION MANAGEMENT PLANS FOR WORK ZONES — `004_20.htm` (page 5)
    - What is a Transportation Management Plan? — `004_20.htm` (page 5)
    - What are the Components of a Transportation Management Plan? — `004_20.htm` (page 5)
    - Why is a Transportation Management Plan Needed? — `004_20.htm` (page 5)
    - When is a Transportation Management Plan Needed? — `004_20.htm` (page 5)
    - Who Needs to be Involved in the Development of a Transportation Management Plan? — `004_20.htm` (page 5)
    - What is the Process for Developing a Transportation Management Plan? — `004_20.htm` (page 5)
    - Factors Impacting the Need for Work Zone Incident Management — `004_20.htm` (page 5)
  - 3.0 TRAFFIC INCIDENT MANAGEMENT CONCEPTS IN HIGHWAY WORK ZONES — `005_30.htm` (page 6)
    - Planning and Coordinating With Incident Response Agencies — `005_30.htm` (page 6)
    - The Incident Command System and Unified Command — `005_30.htm` (page 6)
    - Assessing the Need for Traffic Incident Management in Work Zones — `005_30.htm` (page 6)
    - The Planning Process — `005_30.htm` (page 6)
  - 4.0 PRE-CONSTRUCTION STRATEGIES AND ACTIVITIES — `006_40.htm` (page 7)
    - Role of the Contractor/Construction Personnel in Work Zone Incident Management — `006_40.htm` (page 7)
    - Institutional Arrangement and Agreements — `006_40.htm` (page 7)
    - Coordination with Existing Incident Management Programs — `006_40.htm` (page 7)
    - Alternate Route Planning — `006_40.htm` (page 7)
    - Training — `006_40.htm` (page 7)
    - Information Sharing — `006_40.htm` (page 7)
    - Liability and Legal Issues — `006_40.htm` (page 7)
  - 5.0 INCIDENT MANAGEMENT STRATEGIES AND TECHNIQUES FOR USE IN WORK ZONES — `007_50.htm` (page 8)
    - Strategies and Techniques for Improving Incident Detection in Work Zones — `007_50.htm` (page 8)
    - Strategies and Techniques for Improving Incident Response — `007_50.htm` (page 8)
    - Strategies and Techniques for Improving Incident Clearance — `007_50.htm` (page 8)
    - Strategies and Techniques for Improving Incident Site Management — `007_50.htm` (page 8)
    - Strategies and Techniques for Improving Incident Information Dissemination to Travelers — `007_50.htm` (page 8)
    - Strategies and Techniques for Improving Incident Information Dissemination to Responders — `007_50.htm` (page 8)
  - 6.0 ENHANCING FUTURE WORK ZONE TRAFFIC INCIDENT MANAGEMENT ACTIVITIES — `008_60.htm` (page 9)
    - Performance Monitoring and Evaluation — `008_60.htm` (page 9)
    - Post-Incident Debriefings — `008_60.htm` (page 9)
    - Documentation, Evaluation, and Lessons Learned — `008_60.htm` (page 9)
  - 7.0 REFERENCES AND FURTHER READING — `009_references.htm` (page 10)

**3. procedure_chunks**

- 67 chunks, 28,061 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Abstract (Technical Report Documentation page, box 16. Abstract); sentences 4-6 (the source has no full stop after "is presented"), page 2, `001_trd.htm`:

> This document addresses the special needs and concerns when managing traffic incidents within a work zone and focuses on incident management as a strategy to be considered in the transportation operations component of the TMP. A description of techniques and strategies that can be used to handle incidents in work zones is presented Some trend-setting approaches used on high-profile construction projects are also showcased as examples of good incident response planning incorporated at the design level.

**5. Usage in our runs**

- Returned by `search_procedures`: **1** times, in 1 question runs. By question: a1 (1).
- Cited in a final report: 0 times.

## 28. WHO-GP-2021

**1. Document**

- doc_id: `WHO-GP-2021`
- Title: Global Plan for the Decade of Action for Road Safety 2021-2030
- Format: PDF (`WHO-GP-2021.pdf`); manifest: PDF, 36 pages, 5.9 MB
- Source: 36 PDF pages
- In the corpus: 33 pages: 3–34, 36
- Not in the corpus: 1–2, 35

**2. Headings**

No outline (the PDF has no outline). Pages in the corpus: 3–34, 36.

**3. procedure_chunks**

- 31 chunks, 13,266 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose (one sentence; it is the whole text of page 3), p. 3:

> This Global Plan has been developed by the World Health Organization and the United Nations Regional Commissions, in cooperation with partners in the United Nations Road Safety Collaboration and other stakeholders, as a guiding document to support the implementation of the Decade of Action 2021–2030 and its objectives.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## 29. EUEIP-RH-2021

**1. Document**

- doc_id: `EUEIP-RH-2021`
- Title: Reference Handbook for harmonized ITS Core Service Deployment in Europe (TMS-06 Incident Warning and Management section)
- Format: PDF (`EUEIP-ReferenceHandbook_accessible.pdf`); manifest: PDF, 366 pages, 16.2 MB
- Source: 366 PDF pages
- In the corpus: 12 pages: 218–229
- Not in the corpus: the other 354 pages

**2. Headings**

From the PDF outline: 56 entries, 1 pointing to pages in the corpus, 1 of them headings found in the extracted text. Levels shown: 3; headings listed: 1; deeper headings not listed: 0.

- 4.7  TMS-06 Incident Warning and Management — p. 218

**3. procedure_chunks**

- 15 chunks, 5,408 tokens (sum of `n_tokens`; Qwen3-4B tokenizer), corpus_version v0.2

**4. Statement of purpose / abstract**

Statement of purpose of section 4.7 TMS-06 ("ITS service definition", then "ITS service objective"), p. 218:

> Incident management (IM) is defined as the implementation of a systematic, planned and coordinated set of responsive actions and resources to prevent accidents in potentially dangerous situations and to handle incidents safely and quickly. It proceeds through a cycle of several phases: from incident detection to restoration of normal traffic conditions, including the use of immediate and advance notice of possible dangers or problems, i.e. warnings, in order to prevent accidents. … Incident warning and management have two main goals: a) to prevent or minimize the risk of incidents or the consequences of incidents; b) to manage and resolve incidents in a safe, effective and expeditious way regarding the following three aspects in order of priority as follows: safety, mobility of traffic flow and control and repair of damage.

**5. Usage in our runs**

- Returned by `search_procedures`: 0 times. Cited in a final report: 0 times.

## Run folders counted

| folder | question runs | search_procedures calls | chunks returned | final reports | citations |
|---|---:|---:|---:|---:|---:|
| `results/assistant/dev_runs_v1` | 8 | 3 | 5 | 7 | 3 |
| `results/assistant/dev_runs_v1_1` | 8 | 4 | 6 | 8 | 3 |
| `results/assistant/dev_runs_v1_2` | 24 | 10 | 16 | 22 | 7 |
| `results/assistant/dev_runs_v1_3` | 24 | 9 | 27 | 24 | 9 |
| `results/assistant/dev_runs_v1_4` | 45 | 27 | 81 | 37 | 19 |
| `results/assistant/dev_runs_v1_4_smoke` | 1 | 1 | 3 | 1 | 1 |
| `results/assistant/dev_runs_v1_a1_smoke` | 1 | 1 | 1 | 1 | 1 |
| `results/assistant/dev_runs_v1_a6_smoke` | 1 | 0 | 0 | 1 | 0 |
| `results/assistant/heldout_runs_v1` | 33 | 6 | 18 | 30 | 3 |
| **Total** | **145** | **61** | **157** | **131** | **46** |

