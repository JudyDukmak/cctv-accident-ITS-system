# Corpus v0.2: follow-up review (read-only)

Date: 2026-12-10. No change was made to the corpus, the chunks, the database or the manifest. The only state change
was restarting the event API (item 1).

The only files written were:
- this file;
- `results/corpus/v02/latency_check_v02.txt` and `.json`;
- `results/corpus/v02/run_log_api_restart.txt`;
- `corpus/CORPUS_PIPELINE_SETTINGS_v0.2.md` (item 5);
- the "Final state" table at the top of `corpus/WEEK12_CORPUS_V02_REPORT.md` (item 6).

## 1. Search latency (3.3 s → 14.3 s)

**What was done:**
- The old API process was stopped and restarted with the same command:
  `.venv-event-service\Scripts\python.exe -m uvicorn src.event_service.api:app --port 8000`.
  The old process was PIDs 22020 and 23512, started 2026-12-07 15:45 local time.
- 2 warm-up queries, then the 8 P9 queries twice through `GET /procedures/search` (k = 5).
- The same 8 queries twice in a separate process, timing each stage. This used the same SQL, models and settings as
  `search_procedures`: FTS 20, vector 20, RRF k = 60, reranking 20.

**End-to-end through the restarted API:**

| Run | Mean | Min | Max |
|---|---|---|---|
| warm-up 1 (loads the models) | 12.99 s | | |
| warm-up 2 | 3.08 s | | |
| round 1 (8 queries) | 3.21 s | 3.13 s | 3.27 s |
| round 2 (8 queries) | 3.25 s | 3.15 s | 3.32 s |

**Per stage (16 queries, warm):**

| Stage | Mean | Max |
|---|---|---|
| FTS (SQL, top 20) | 2.4 ms | 3.6 ms |
| Query embedding (bge-small) | 11.5 ms | 14.2 ms |
| Vector search (SQL, HNSW, top 20) | 2.1 ms | 2.7 ms |
| RRF fusion | < 0.1 ms | < 0.1 ms |
| Fetch the 20 texts | 1.4 ms | 1.6 ms |
| **Reranker (bge-reranker-base, 20 pairs)** | **3,292 ms** | 3,397 ms |
| Total | 3,310 ms | 3,414 ms |

**Devices:**
- The embedder and the reranker both run on **CPU**: `device="cpu"` is hard-coded in `procedures.py` (l.60, l.67).
- The installed torch is `2.15.0+cpu`, so CUDA is not available in `.venv-event-service`.
- torch uses 16 threads (default); the machine has 24 logical CPUs.
- Every query reranks 20 pairs with max length 512.
- During this check the laptop was on AC power (Win32_Battery status 2), with the "Turbo" power plan active.

**Comparison with the P9 run:**
- The settings are the same: top 20 + top 20, RRF 60, 20 reranked, k = 5, same model revisions.
- The P9 run (2026-12-07 12:46 UTC, 3.3 s per query) used the **same API process**, about one minute after it was
  started.
- The v0.2 runs on 2026-12-09 (14.3 s per query) used that same process, about two days later.
- After the restart, the same queries take 3.2 s again, on the v0.2 library.

**Most likely cause:** the state of the long-running API process, not the corpus, the code or the settings.

**Why the corpus is not the cause:**
- The reranker cost depends only on the 20 pairs (each up to 512 tokens), not on the library size.
- The SQL stages take a few milliseconds.

**Not identified:** the exact mechanism. Possible causes:
- Windows throttling a detached background process (power or EcoQoS) after its console session ended;
- CPU contention from other work running at the time of the v0.2 runs.

**Practical note:** restart the API before any latency measurement. The reranker takes 99.5% of the query time; that is
a separate design question and nothing was changed.

## 2. Suspicious titles

### TIM-PR-RES-2008: "# TRAFFIC INCIDENT MANAGEMENT IN HAZARDOUS MATERIALS SPILLS IN INCIDENT CLEARANCE"

Two raw files of TIM-PR-RES-2008 carry this `<h1>`:

| File | URL (`download.json` `page_urls`) | HTML `<title>` |
|---|---|---|
| `001_trd.htm` | https://ops.fhwa.dot.gov/publications/fhwahop08060/trd.htm | "Traffic Incident Management Resource Management: Technical Report Documentation and Quality Assurance Statement - FHWA O…" |
| `009_references.htm` | https://ops.fhwa.dot.gov/publications/fhwahop08060/references.htm | "Traffic Incident Management Resource Management: 7.0 References - FHWA Office of Operations" |

The `<title>` and the URLs (`fhwahop08060`) belong to the Resource Management primer. **The `<h1>` is wrong on the
publisher's pages**: it carries the title of the HAZMAT primer (`fhwahop08058`), so the error is in the source HTML,
not in our extraction.

**`001_trd.htm`:**
- First 300 characters of body text, after the h1 lines are removed. The extracted text still began with the
  "Contents >>" breadcrumb, which the extractor now removes:
  `Contents >> Technical Report Documentation ## Quality Assurance Statement The U.S. Department of Transportation provides high-quality information to serve Government, industry, and the public in a manner that promotes public understanding. Standards and policies are used to ensure and maximize the q`
- **In TIM-PR-HAZMAT-2008?** Partly. The FHWA Quality Assurance Statement (body characters 60–260) also appears in
  TIM-PR-HAZMAT-2008, because it is boilerplate on every FHWA primer. The full page body (first 2,000 characters) is
  not in HAZMAT.

**`009_references.htm`:**
- First 300 characters:
  `Contents >> References ## 7.0 REFERENCES AND SUGGESTED READING 1. Administration. Traffic Incident Management Partners. Retrieved May 5, 2008 fromhttps://ops.fhwa.dot.gov/incidentmgmt/about/tim_partners.htm#le. Last modified November 3, 2006. 2. Carson, Jodi, Jennifer Nee and Stephanie MacLachlan. N`
- **In TIM-PR-HAZMAT-2008?** No.

**In the library:** the wrong title appears in 4 TIM-PR-RES-2008 chunks: `#p001#c02`, `#p002#c00`, `#p002#c01`,
`#p003#c00`. It also appears, correctly, in `TIM-PR-HAZMAT-2008#p001#c00`.

### SSP-FOG-2010: "# SERVICE LIBRE"

| File | URL | HTML `<title>` |
|---|---|---|
| `007_s5.htm` | https://ops.fhwa.dot.gov/publications/fhwahop10014/s5.htm | "Field Operations Guide for Safety/Service Patrols: Reference - FHWA Office of Operations" |

The h1 lines on this page are: `# Field Operations Guide for Safety/Service Patrols`, `# Reference`, `# FREE SERVICE`,
`# SERVICIO GRATIS`, `# SERVICE LIBRE`, `# FREIER SERVICE`, `# SERVIZIO LIBERO`, `# SERVICE LIBRE` (twice) and
`# SERVIÇO LIVRE`.

These are "FREE SERVICE" in several languages, part of the guide's reference material (a multilingual sign or card
that patrols show to motorists). They are marked up as `<h1>` on the publisher's page. **This is real page content,
not a wrong title.**

First 300 characters of body text (h1 lines removed):
`Table of Contents ## Incident Management Structure Responders use the National Incident Management System (NIMS), a common framework for effective resolution of incidents large and small, including traffic incidents. ### National Incident Management System (NIMS) NIMS was created by the Department o`

It was not compared with another document, as no second document was named.

## 3. Page numbers not detected

The edge lines below are from the raw page text, before cleaning. "Best offset found on" is the result of
`page_number_offset` on the whole document.

**Finding:** in all five documents the page number sits **inside** a running header or footer line, together with
text. Examples:
- "Page 6-18 Part II";
- "2010 Traffic Incident Management Handbook Update 23";
- "14 Emergency Vehicle Visibility and Conspicuity Study";
- "Simplified Guide to the Incident Command System for Transportation Professionals 29";
- "218 4 TMS - Traffic Management services".

These lines never match the number-only `PAGE_NUM_LINE`, so no offset is found, which is correct for that rule. The
repeated-line rule does not remove them either:
- the header text alternates between odd and even pages ("Chapter 6 Handbook…" vs "Handbook… Chapter 3"; number
  before vs after the title), so each variant appears on ≤ 50% of the pages;
- in EUEIP-RH-2021, "N 4 TMS - Traffic Management services" appears only in chapter 4, which is less than 50% of the
  366 pages.

### TMC-OPS-HB (198 pages; best offset found on 0/195 pages)
```
p30  first: ['Chapter 2 Handbook for Developing a TMC Operations Manual', '• Regional traffic control,', '• Traffic incident management system,']
     last:  ['• TMC HOV lane management,', '• TMC incident detection,', 'Page 2-2 Part I']
p69  first: ['Handbook for Developing a TMC Operations Manual Chapter 3', '• Traffic data to support historical trends, data analyses, etc.; and', '• Guidance to operators of what to keep, log, save, or discard in']
     last:  ['tenance, and construction, commercial vehicle operations, and border', 'activities, etc.).', 'Part I Page 3-33']
p109 first: ['Handbook for Developing a TMC Operations Manual Chapter 5', '5.3.3.11. Building Security', 'Building security is an important consideration for a TMC because of']
     last:  ['them. It is still prudent to include a brief paragraph or two in the TMC', 'Operations Manual indicating that these policies exist and referencing', 'Part II Page 5-13']
p148 first: ['Chapter 6 Handbook for Developing a TMC Operations Manual', 'ures. This is not an exhaustive list from the literature but rather a com-', 'pilation of those items and advice that are commonly accepted and in-']
     last:  ['o Average travel time', 'o Average trip length', 'Page 6-18 Part II']
p188 first: ['Chapter 8 Handbook for Developing a TMC Operations Manual', '• Hours of operation – workdays, holidays, weekends, nights,', 'special events, and emergencies.']
     last:  ['8.3.4. Traffic Monitoring (Section 5.4.4)', 'Description of traffic monitoring devices such as:', 'Page 8-4 Part III']
```
Format: "Page <chapter>-<n> Part <I|II|III>" or "Part <…> Page <chapter>-<n>" in the footer; "Chapter N Handbook…" in the
header.

### TIM-HB-2010 (116 pages; best offset found on 0/108 pages)
```
p17  first: ['List of Abbreviations January 2010', 'NG Next-Generation', 'NGA National Governors Association']
     last:  ['the Handbook TIM Handbook', 'TIM Traffic Incident Management', '2010 Traffic Incident Management Handbook Update ix']
p41  first: ['TIM Strategic Program Elements January 2010', '2.4 TIM Performance Measurement', 'Performance measurement is essential to leverage limited resources. To determine the program’s']
     last:  ['33 Science Applications International Corporation (SAIC): Draft Focus State Initiative Traffic Incident Management Performance Measures Final Task Report,', 'FHWA, July 2008, p. 4.', '2010 Traffic Incident Management Handbook Update 23']
p64  first: ['TIM Tactical Program Elements January 2010', 'A number of States have made the Move It law applicable only when a crash occurs on a limited', 'access highway, expressway, or multiple lane highway. Several States’ laws include statutory']
     last:  ['68 Connecticut Statutes, Chapter 248, Section 14-224(d).', '69 Missouri Revised Statutes, Chapter 304, Section 151, available online: http://www.moga.mo.gov/statutes/C300-399/3040000151.HTM.', '46 2010 Traffic Incident Management Handbook Update']
p87  first: ['TIM Tactical Program Elements January 2010', 'particularly during nighttime operations.116 The USFA Emergency Vehicle Safety Initiative,117 a', 'project with a long-term goal of reducing the number of firefighters killed when responding to']
     last:  ['http://www.usfa.dhs.gov/downloads/pdf/publications/fa_323.pdf.', '123 ERSI SOP.', '2010 Traffic Incident Management Handbook Update 69']
p110 first: ['TIM Program Support — Communications and Information Exchange January 2010', '• Traffic Incident Management Systems (April 2008). The United States Fire Administration', 'published the Traffic Incident Management Systems, its final list of recommendations,']
     last:  ['150 A Joint Operations Policy Statement, prepared and agreed to by the WSP and WSDOT, February 13, 2002, available online:', 'http://tmcpfs.ops.fhwa.dot.gov/cfprojects/uploaded_files/washington%20joint%20operations%20policy.doc.', '92 2010 Traffic Incident Management Handbook Update']
```
Format: the footer is "2010 Traffic Incident Management Handbook Update <n>" (odd pages) or "<n> 2010 Traffic…"
(even pages). Roman numerals are used in the front matter. The header is "<section> January 2010". Footnotes
(e.g. "33 Science Applications…") sit just above the footer.

### USFA-FA323 (45 pages; best offset found on 0/45 pages)
```
p7   first: ['EXECUTIVE SUMMARY', 'Over the past decade, numerous law enforcement officers, firefighters, and emergency medical services', '(EMS) workers were injured or killed along roadways throughout the United States. In 2008, as with the']
     last:  ['Table 2.', '', 'Emergency Vehicle Visibility and Conspicuity Study 5']
p16  first: ['not necessarily imply a “better” material. Different sheeting types have other properties that make them', 'more or less suitable for a particular application (e.g., cost, flexibility, durability, ease-of-installation, color,', 'customization, etc.). Furthermore, while beaded sheeting is relatively less efficient than microprismatic']
     last:  ['the overall scheme for making the vehicle (and rider) highly visible to surrounding traffic.', '', '14 Emergency Vehicle Visibility and Conspicuity Study']
p25  first: ['attention to how it might be interpreted by approaching drivers. Additional research is needed to determine', 'the effects of varying levels of conspicuity treatments under different scenarios (i.e., during an emergency', 'response versus stopped along the roadside).']
     last:  ['a recommendation echoed by Tijerina, et al. (2003) for improving the safety of the Ford Crown Victoria', '', 'Emergency Vehicle Visibility and Conspicuity Study 23']
p34  first: ['Lum, H.S. (1979). Evaluation of techniques for warning off slow moving vehicles ahead: Executive sum-', 'mary. Federal Highway Administration: Washington, DC. Report# FHWA-RD-79-97.', 'Lyles, R.W. (1980). Effective warning devices for parked/disabled vehicles: Executive summary. Federal']
     last:  ['portation Research Board: Washington, DC.', '', '32 Emergency Vehicle Visibility and Conspicuity Study']
p43  first: ['along the way to be consistent. What would you do if you came to a stop sign that was triangular in shape', 'with white letters on a blue background? Stop signs are the same shape and color in every State. Yet, as a', 'kid, I remember seeing yellow stop signs with black lettering. A consistent national average has its safety']
     last:  ['of the NFPA on the referenced subject, which is represented only by the standard in its entirety.', '', 'Emergency Vehicle Visibility and Conspicuity Study 41']
```
Format: the footer is "Emergency Vehicle Visibility and Conspicuity Study <n>" or "<n> Emergency Vehicle…", printed
page = PDF page − 2. Each footer is preceded by a lone glyph `` (a decorative bullet).

### ICS-GUIDE-2006 (64 pages; best offset found on 1/63 pages)
```
p10  first: ['In reading this Guide, it is important to keep in mind that the vast majority of highway', 'incidents are relatively minor and do not require formal implementation of the ICS, as', 'illustrated schematically in Exhibit 1-3. During minor highway incidents, which often']
     last:  ['ytixelpmoc', 'Exhibit 1-3: Highway Incidents', 'Requiring Formal Use of ICS']
p22  first: ['Exhibit 2-5: Responsibilities of the Operations Section Chief', '● Manage tactical operations ● Request additional resources to support tactical', 'operations through the IC or UC']
     last:  ['���������� ���������� ����������', '������������������� ������������������� �������������������', '16 Simplified Guide to the Incident Command System for Transportation Professionals']
p35  first: ['Exhibit 3-2: Examples of Unified Command Applications', 'Incident Scope Description Example of UC Composition', 'Multi-jurisdictional • Some UC agencies have the same Wildfire spanning a city boundary']
     last:  ['to the next is to designate a Deputy Operations Section Chief representing an assisting', 'agency in UC that has functional authority over a future mission.', 'Simplified Guide to the Incident Command System for Transportation Professionals 29']
p48  first: ['• Occurrence or potential for fire or hazardous materials release', '• Weather conditions', '• Criminal or terrorist activity']
     last:  ['weN', 'fo', 'ysetruoC']
p61  first: ['General Staff: Personnel assigned by Command to', 'lead each functional area, or section, of the ICS organi-', 'zation. An individual section leader is known as a chief.']
     last:  ['dent, including the current and forecasted situation and', 'the status of assigned resources.', 'Simplified Guide to the Incident Command System for Transportation Professionals 55']
```
Format: the footer is "Simplified Guide to the Incident Command System for Transportation Professionals <n>" or
"<n> Simplified Guide…", printed page = PDF page − 6. Some pages have no footer.

Other text-quality issues seen here:
- **Reversed text** from rotated labels: "ytixelpmoc" = "complexity"; "weN / fo / ysetruoC" = "Courtesy of New…".
- **Glyphs without a Unicode mapping**, shown as `�`, on p22. This comes from an exhibit graphic.

### EUEIP-RH-2021 (selected pages 218–229; best offset over the whole PDF found on 6/363 pages)
```
p218 first: ['218 4 TMS - Traffic Management services', '4.7 TMS-06 Incident Warning and Management', '4.7.1 ITS service at a glance']
     last:  ['ITS service key words', 'incident, management, responders, emergency response, accident', 'Reference Handbook for harmonized ITS Core Service Deployment in Europe']
p221 first: ['4.7.3 Harmonization requirements and advice', '4.7.3.1 ITS service definition', 'Incident management is defined as the implementation of a systematic, planned and coordinated']
     last:  ['2', 'ecafretnI', '221 4 TMS - Traffic Management services']
p224 first: ['224 4 TMS - Traffic Management services', 'It is essential to take this legal framework into account in the organization and the cooperation of', 'multiple partners.']
     last:  ['applicable be in line with International Law (Vienna Convention) and national laws. Some', 'examples of this are as follows:', 'Reference Handbook for harmonized ITS Core Service Deployment in Europe']
p227 first: ['227 4 TMS - Traffic Management services', '4.7.3.7 Required standards and specifications', 'Technical advice:']
     last:  ['IFR3) should be profiled based on ETSI EN 302 637-2 using the CAR 2 CAR Communication', 'Consortium Basic System Profile.', 'Referenc…']
p229 first: ['229 4 TMS - Traffic Management services', '4.7.3.8.2 Level of Service Criteria related to Operating Environment', '— LoSR1: Given that pre-deployment surveys and evaluations provide the necessary evidence to']
     last:  ['Recommendatons for LoS per OE: M Minimum LoS recommended O Optimum LoS recommended', 'OM Minimum = Optimum NA Non relevant', 'Reference Handbook for harmonized ITS Core Service Deployment in Europe']
```
Format: the page number is inside the chapter header, "<n> 4 TMS - Traffic Management services" (at the top or the
bottom of the page), printed page = PDF page. The title footer "Reference Handbook for harmonized ITS…" is already
removed by the repeated-line rule (351 removals). p221 also has a reversed label ("ecafretnI" = "Interface") and a
lone "2" from a figure.

### Running headers and footers still present in the library chunks

| doc_id | Pattern | Lines in chunks |
|---|---|---|
| TMC-OPS-HB | `^Page \d+-\d+ Part I+$` | 73 |
| TMC-OPS-HB | `^Part I+ Page \d+-\d+$` | 92 |
| TMC-OPS-HB | contains "Handbook for Developing a TMC Operations Manual" | 192 |
| TIM-HB-2010 | ends with "January 2010" | 105 |
| TIM-HB-2010 | `^2010 Traffic Incident Management Handbook Update [ivxlc\d]+$` | 33 |
| USFA-FA323 | `^\d+ Emergency Vehicle Visibility and Conspicuity Study$` | 19 |
| USFA-FA323 | `^Emergency Vehicle Visibility and Conspicuity Study \d+$` | 20 |
| USFA-FA323 | lone `` glyph | 39 |
| ICS-GUIDE-2006 | contains "Simplified Guide to the Incident Command" | 59 |
| EUEIP-RH-2021 | `^\d+ 4 TMS - Traffic Management services$` | 10 |

Some of these counts include the same text used as a title inside the document (for example, the TMC-OPS-HB title
on its cover).

## 4. TSM-CH8-2026: selected pages that are contents, list or index pages

The 54 selected pages include 8 such pages (in the TSM contents, "LIST OF FIGURES" is printed p586 and the index
follows "LIST OF PLANS"). Together they give **29 chunks** that start on them (2 + 2 + 2 + 3 + 5 + 5 + 5 + 5).

**Why they are selected:** they mention the keywords (incident, emergency, police, …) at least 3 times in section
titles or index entries.

**Why the TOC rule misses them:** they have no dot leaders and no 2+ space gap, so they do not match `TOC_LINE`.

| PDF page | Kind | Chunks starting on it | Chunks covering it | First 200 characters |
|---|---|---|---|---|
| 5 | contents | 2 (`#p005#c00`, `#p005#c01`) | 2 | `CONTENTS 1 INTRODUCTION 10 1.1 Overview 10 1.2 Definitions 11 1.3 Responsibility 12 1.4 References 13 1.5 Format 14 1.6 Further information 14 1.7 Legal status 15 2 GENERAL 18 2.1 Concepts and objecti` |
| 6 | contents | 2 (`#p006#c00`, `#p006#c01`) | 3 | `4.9 Speed control/temporary speed limits on high-speed roads 75 4.10 Identification of relevant reduced speed limits for other roads 79 4.11 Additional speed limit information signs 80 4.12 Use of var` |
| 8 | contents | 2 (`#p008#c00`, `#p008#c01`) | 3 | `7.9 Guide islands 265 7.10 Hard shoulder working 265 7.11 Island sites 269 7.12 Restriction of heavy goods vehicles / wide vehicles 270 7.13 Wider carriageways on motorways 271 7.14 Static traffic man` |
| 594 | list of figures | 3 (`#p594#c00`–`c02`) | 4 | `LIST OF FIGURES Figure 7.35 Cross section of tidal flow layout for full contraflow on two-lane carriageways 360 Figure 7.36 Schematic of tidal flow layout for full contraflow on three-lane carriageway` |
| 603 | index | 5 (`#p603#c00`–`c04`) | 6 | `INDEX edge of carriageway marking 4.15.8, 4.15.11, 4.21.2, gantry signing 4.12.3, 4.12.5, 5.4.3, 7.13.6–10, 11.7.13 4.21.21, 4.47 “GET IN LANE” panel 7.16, 7.17, A5 electrical illumination 4.8.38, 5.5` |
| 604 | index | 5 (`#p604#c00`–`c04`) | 5 | `INDEX “Ice” plate 5.11.25 legislation 1.1, B1 illumination of signs 4.8.38, 5.5, 6.9.5, 9.9.1, 9.13.2, disability 1.7.10, 4.51 A4, A8 at survey sites 12.4.8 impact protection vehicle 4.34.27, 5.18.9, ` |
| 606 | index | 5 (`#p606#c00`–`c04`) | 5 | `INDEX “NARROW LANES” 5.12, 7.17, 7.18, 7.26 “Sign erection” 5.11.4 “REJOIN MAIN CARRIAGEWAY” 5.12, 7.2.14, “Sign maintenance” 5.11.4 7.19, 8.7.6–7, A4, A5 “STAY IN LANE” 5.12, 7.16, 7.17, 7.25.20–21, ` |
| 609 | index | 5 (`#p609#c00`–`c04`) | 6 | `INDEX structure and scope of the Chapter 1.1, 1.2 “TEMPORARY ROAD SURFACE” sign 4.46.5, studs 4.21, 4.21.28 4.46.10, 5.11.40 temporary reflective road 2.2.11, 4.21.2, 4.21.3, 4.21.29 supervision by po` |

"Chunks covering it" also counts a chunk that starts on an earlier selected page and continues onto this page
(e.g. `#p541#c00` runs on to p594).

Retrieval impact: `TSM-CH8-2026#p606#c01` (an index chunk) is the 3rd result of the sample query "unprotected
accident area information content", with a reranker score of +0.065.

## 5. Settings document

`corpus/CORPUS_PIPELINE_SETTINGS_v0.2.md` lists every setting with the file and line where it is defined: extraction,
cleaning, page selection, chunking, dedup, embedding, table and indexes, and retrieval.

Library defaults are marked "default" and were read from the installed packages or the server:
- pdfplumber tolerances 3/3;
- sentence-transformers batch size 32;
- max length 512;
- torch threads 16;
- `hnsw.ef_search` 40.

The HNSW `m` and `ef_construction` values have no reloptions on the index. Their values (16 / 64) are pgvector's
documented defaults and are marked as such, not read from the server.

## 6. Report "Final state" table

A "Final state" table was added at the very top of `corpus/WEEK12_CORPUS_V02_REPORT.md`:
- 29 documents, 792 pages;
- 1,817 / 1,786 chunks, 700,129 tokens;
- library sha256 `f3811ec8…`;
- 1,786 database rows;
- P9 8/8.

No other section was changed.

Note: section 1 of the report gives 793 pages extracted before TOC removal; it is 792 now. One TOC page (CEDR-TIM-2011
p6) became empty and is dropped as an empty page.
