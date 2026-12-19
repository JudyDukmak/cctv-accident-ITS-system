# Arms v1b Arm 3b: retrieval check with fts_or (without the model)

fts_or run 2026-12-19T05:03:41+03:00 to 2026-12-19T05:03:42+03:00; script `scripts/run_arms_retrieval_check_v1b.py`; 1743 procedure chunks; one READ ONLY transaction (rolled back); k = 5; each query timed 3 times after a warm-up (identical lists in every repeat). The modes hybrid, fts, vector, hybrid_norerank are copied from `arms_retrieval_check_v1.json` (sha256 1d70d6301a25..., run 2026-12-18T19:35:49+03:00 to 2026-12-18T19:38:20+03:00), not rerun; same 14 queries, same hit rules.

Modes: **hybrid** = FTS top 20 + vector top 20 -> RRF k=60 -> bge-reranker-base -> top k (the default); **fts** = full-text search alone, websearch_to_tsquery (AND) (Arm 3); **vector** = bge-small cosine top k (v1 script only); **hybrid_norerank** = FTS + vector + RRF k=60, no reranker (v1 script only); **fts_or** = the lexemes of plainto_tsquery('english', q) joined with | (OR), ranked by ts_rank_cd, top k (Arm 3b).

Hit rules: dev = doc_id in relevant_doc_ids AND text matches must_match (the file's hit_rule); arms = doc_id in the question's expected_doc_ids, with the question text as the query. hit@3 is what the model sees with k = 3. first-hit rank = rank of the first relevant chunk in the top 5. Latencies of the copied modes are from the v1 run (hybrid includes the models in process); fts_or latency is from this run.

## Summary: dev_retrieval_queries.json (8 queries)

| mode | hit@1 | hit@3 | hit@5 | mean first-hit rank (hits) | < 5 results | no result | mean latency s | max latency s |
|---|---|---|---|---|---|---|---|---|
| hybrid | 7/8 | 8/8 | 8/8 | 1.12 | 0 | 0 | 3.2886 | 3.3647 |
| fts | 5/8 | 6/8 | 6/8 | 1.17 | 4 | 1 | 0.0017 | 0.0025 |
| vector | 6/8 | 8/8 | 8/8 | 1.25 | 0 | 0 | 0.0134 | 0.0155 |
| hybrid_norerank | 6/8 | 8/8 | 8/8 | 1.38 | 0 | 0 | 0.0173 | 0.0519 |
| fts_or | 6/8 | 7/8 | 7/8 | 1.29 | 0 | 0 | 0.0227 | 0.0353 |

## Summary: arms questions with expected_doc_ids (h8, d1, d2, d3, d4, d6)

| mode | hit@1 | hit@3 | hit@5 | mean first-hit rank (hits) | < 5 results | no result | mean latency s | max latency s |
|---|---|---|---|---|---|---|---|---|
| hybrid | 3/6 | 3/6 | 3/6 | 1 | 0 | 0 | 3.3448 | 3.4155 |
| fts | 0/6 | 0/6 | 0/6 | - | 6 | 5 | 0.0014 | 0.0020 |
| vector | 1/6 | 3/6 | 3/6 | 2.33 | 0 | 0 | 0.0137 | 0.0151 |
| hybrid_norerank | 0/6 | 3/6 | 3/6 | 2.67 | 0 | 0 | 0.0159 | 0.0171 |
| fts_or | 0/6 | 1/6 | 1/6 | 3 | 0 | 0 | 0.0166 | 0.0323 |

## Summary: both sets (14 queries)

| mode | hit@1 | hit@3 | hit@5 | mean first-hit rank (hits) | < 5 results | no result | mean latency s | max latency s |
|---|---|---|---|---|---|---|---|---|
| hybrid | 10/14 | 11/14 | 11/14 | 1.09 | 0 | 0 | 3.3127 | 3.4155 |
| fts | 5/14 | 6/14 | 6/14 | 1.17 | 10 | 6 | 0.0016 | 0.0025 |
| vector | 7/14 | 11/14 | 11/14 | 1.55 | 0 | 0 | 0.0135 | 0.0155 |
| hybrid_norerank | 6/14 | 11/14 | 11/14 | 1.73 | 0 | 0 | 0.0167 | 0.0519 |
| fts_or | 6/14 | 8/14 | 8/14 | 1.50 | 0 | 0 | 0.0201 | 0.0353 |

## First-hit rank per query (- = no hit in the top 5; n = results returned)

| set | id | hybrid | fts | vector | hybrid_norerank | fts_or | query |
|---|---|---|---|---|---|---|---|
| dev | r1 | 1 (n 5) | - (n 0) | 1 (n 5) | 1 (n 5) | 3 (n 5) | How should a traffic management centre operator verify a reported incident using CCTV cameras? |
| dev | r2 | 1 (n 5) | 2 (n 2) | 2 (n 5) | 2 (n 5) | 1 (n 5) | advance warning signs and taper for a lane closure at a traffic incident scene |
| dev | r3 | 1 (n 5) | 1 (n 5) | 2 (n 5) | 1 (n 5) | 1 (n 5) | definition of roadway clearance time and incident clearance time |
| dev | r4 | 1 (n 5) | 1 (n 5) | 1 (n 5) | 1 (n 5) | 1 (n 5) | what is a secondary crash and how can responders prevent secondary crashes |
| dev | r5 | 1 (n 5) | 1 (n 5) | 1 (n 5) | 1 (n 5) | 1 (n 5) | quick clearance laws: driver removal and authority removal of vehicles from the travel lanes |
| dev | r6 | 2 (n 5) | 1 (n 1) | 1 (n 5) | 1 (n 5) | 1 (n 5) | hazardous materials spill on the highway: notification and identification of the material |
| dev | r7 | 1 (n 5) | 1 (n 5) | 1 (n 5) | 1 (n 5) | 1 (n 5) | unified command and the role of the incident commander at a highway incident |
| dev | r8 | 1 (n 5) | - (n 3) | 1 (n 5) | 3 (n 5) | - (n 5) | where should a safety service patrol vehicle be positioned to protect the incident scene |
| arms | h8 | 1 (n 5) | - (n 2) | 1 (n 5) | 2 (n 5) | - (n 5) | what is the procedure for handling a vehicle fire? |
| arms | d1 | - (n 5) | - (n 0) | 3 (n 5) | 3 (n 5) | - (n 5) | a crashed truck is leaking an unknown liquid on the road, what should we do? |
| arms | d2 | 1 (n 5) | - (n 0) | - (n 5) | - (n 5) | - (n 5) | how do we protect the end of the queue behind a crash to prevent secondary crashes? |
| arms | d3 | - (n 5) | - (n 0) | - (n 5) | - (n 5) | - (n 5) | nobody is hurt and both cars can still be driven, what should the drivers do? |
| arms | d4 | - (n 5) | - (n 0) | - (n 5) | - (n 5) | 3 (n 5) | event evt_000233 blocks a lane, what traffic control should be set up around the scene? |
| arms | d6 | 1 (n 5) | - (n 0) | 3 (n 5) | 3 (n 5) | - (n 5) | the driver of a wrecked car that blocks a lane cannot move it, who is allowed to remove it? |

## fts_or: OR query and top 5 per query (chunk_id, * = hit)

### dev r1: How should a traffic management centre operator verify a reported incident using CCTV cameras?

Relevant documents: TIM-HB-2010, TIM-BP-2010, TIM-PR-INFO-2008, VIDEO-SHARE-2021, CAD-TMC-2020, TMC-OPS-HB, FMOH-CH10, EDC6-CAD-2022; must_match `(verif|confirm)\w*[^.]{0,200}(camera|cctv|video)|(camera|cctv|video)[^.]{0,200}(verif|confirm)`

- tsquery: `'traffic' | 'manag' | 'centr' | 'oper' | 'verifi' | 'report' | 'incid' | 'use' | 'cctv' | 'camera'`
- **fts_or** (first hit 3, 0.0283 s): TMC-OPS-HB#p021#c01, FMOH-CH10#p001#c10, TIM-HB-2010#p097#c00*, TIM-PM-2015#p001#c01, TMC-OPS-HB#p116#c01

### dev r2: advance warning signs and taper for a lane closure at a traffic incident scene

Relevant documents: MUTCD-11-6O, TIM-PR-TC-2008, TSM-CH8-2026, TIM-HB-2010, TIM-BP-2010; must_match `taper|advance warning`

- tsquery: `'advanc' | 'warn' | 'sign' | 'taper' | 'lane' | 'closur' | 'traffic' | 'incid' | 'scene'`
- **fts_or** (first hit 1, 0.0203 s): MUTCD-11-6O#p092#c00*, SSP-HB-2008#p006#c20, SSP-FOG-2010#p006#c03, TSM-CH8-2026#p382#c01*, SSP-FOG-2010#p006#c00

### dev r3: definition of roadway clearance time and incident clearance time

Relevant documents: TIM-PM-WEB, TIM-PM-2015, TIM-FSI-2010, TIM-HB-2010, TIM-INTRO-2022; must_match `roadway clearance time|incident clearance time`

- tsquery: `'definit' | 'roadway' | 'clearanc' | 'time' | 'incid' | 'clearanc' | 'time'`
- **fts_or** (first hit 1, 0.0150 s): TIM-PM-2015#p005#c00*, TIM-HB-2010#p042#c00, TIM-PR-WZ-2008#p005#c07, TIM-PR-WZ-2008#p009#c00, TIM-PM-2015#p001#c01*

### dev r4: what is a secondary crash and how can responders prevent secondary crashes

Relevant documents: SEC-CRASH-2023, TIM-PM-WEB, TIM-PM-2015, TIM-HB-2010, NUG-2007, TIM-INTRO-2022, TIM-BP-2010; must_match `secondary (crash|incident|collision)`

- tsquery: `'secondari' | 'crash' | 'respond' | 'prevent' | 'secondari' | 'crash'`
- **fts_or** (first hit 1, 0.0156 s): SEC-CRASH-2023#p019#c00*, SEC-CRASH-2023#p061#c00*, SEC-CRASH-2023#p007#c00*, SEC-CRASH-2023#p023#c02*, SEC-CRASH-2023#p042#c00*

### dev r5: quick clearance laws: driver removal and authority removal of vehicles from the travel lanes

Relevant documents: QC-LAWS-2009, NCHRP-SYN-318, TIM-HB-2010, TIM-BP-2010; must_match `(driver|authority) removal|move it|steer it|quick clearance`

- tsquery: `'quick' | 'clearanc' | 'law' | 'driver' | 'remov' | 'author' | 'remov' | 'vehicl' | 'travel' | 'lane'`
- **fts_or** (first hit 1, 0.0308 s): QC-LAWS-2009#p004#c11*, QC-LAWS-2009#p007#c00*, TIM-BP-2010#p003#c40*, QC-LAWS-2009#p001#c02*, QC-LAWS-2009#p002#c00*

### dev r6: hazardous materials spill on the highway: notification and identification of the material

Relevant documents: TIM-PR-HAZMAT-2008, TIM-HB-2010, TIM-BP-2010; must_match `hazardous material|hazmat`

- tsquery: `'hazard' | 'materi' | 'spill' | 'highway' | 'notif' | 'identif' | 'materi'`
- **fts_or** (first hit 1, 0.0162 s): TIM-PR-HAZMAT-2008#p005#c03*, TIM-PR-HAZMAT-2008#p005#c04*, TIM-PR-HAZMAT-2008#p006#c00*, TIM-PR-HAZMAT-2008#p005#c01*, TIM-PR-HAZMAT-2008#p012#c01*

### dev r7: unified command and the role of the incident commander at a highway incident

Relevant documents: ICS-GUIDE-2006, TIM-HB-2010, TIM-BP-2010, NUG-2007, FMOH-CH10; must_match `unified command|incident command`

- tsquery: `'unifi' | 'command' | 'role' | 'incid' | 'command' | 'highway' | 'incid'`
- **fts_or** (first hit 1, 0.0238 s): ICS-GUIDE-2006#p017#c01*, ICS-GUIDE-2006#p011#c01*, ICS-GUIDE-2006#p016#c00*, TIM-BP-2010#p003#c24*, ICS-GUIDE-2006#p011#c00*

### dev r8: where should a safety service patrol vehicle be positioned to protect the incident scene

Relevant documents: SSP-FOG-2010, SSP-HB-2008, TIM-HB-2010, USFA-FA323, CEDR-TIM-2011, TIM-PR-TC-2008; must_match `(position|park|block)\w*[^.]{0,200}(vehicle|patrol|truck|lane)|(vehicle|patrol|truck)[^.]{0,200}(position|park|block)`

- tsquery: `'safeti' | 'servic' | 'patrol' | 'vehicl' | 'posit' | 'protect' | 'incid' | 'scene'`
- **fts_or** (first hit -, 0.0316 s): SSP-HB-2008#p004#c04, ICS-GUIDE-2006#p011#c01, SSP-HB-2008#p003#c01, SSP-HB-2008#p005#c00, SSP-HB-2008#p005#c08

### arms h8: what is the procedure for handling a vehicle fire?

Relevant documents: SSP-FOG-2010

- tsquery: `'procedur' | 'handl' | 'vehicl' | 'fire'`
- **fts_or** (first hit -, 0.0137 s): TMC-OPS-HB#p178#c00, QC-LAWS-2009#p005#c03, QC-LAWS-2009#p006#c06, TIM-HB-2010#p076#c00, QC-LAWS-2009#p005#c04

### arms d1: a crashed truck is leaking an unknown liquid on the road, what should we do?

Relevant documents: TIM-PR-HAZMAT-2008

- tsquery: `'crash' | 'truck' | 'leak' | 'unknown' | 'liquid' | 'road'`
- **fts_or** (first hit -, 0.0126 s): SEC-CRASH-2023#p023#c02, SEC-CRASH-2023#p019#c00, SEC-CRASH-2023#p007#c00, SEC-CRASH-2023#p023#c07, SEC-CRASH-2023#p054#c00

### arms d2: how do we protect the end of the queue behind a crash to prevent secondary crashes?

Relevant documents: SSP-FOG-2010, TIM-BP-2010

- tsquery: `'protect' | 'end' | 'queue' | 'behind' | 'crash' | 'prevent' | 'secondari' | 'crash'`
- **fts_or** (first hit -, 0.0146 s): SEC-CRASH-2023#p019#c00, SEC-CRASH-2023#p007#c00, SEC-CRASH-2023#p023#c02, SEC-CRASH-2023#p041#c00, SEC-CRASH-2023#p061#c00

### arms d3: nobody is hurt and both cars can still be driven, what should the drivers do?

Relevant documents: TIM-HB-2010

- tsquery: `'nobodi' | 'hurt' | 'car' | 'still' | 'driven' | 'driver'`
- **fts_or** (first hit -, 0.0068 s): QC-LAWS-2009#p004#c09, TIM-BP-2010#p003#c40, QC-LAWS-2009#p006#c14, QC-LAWS-2009#p006#c00, QC-LAWS-2009#p006#c05

### arms d4: event evt_000233 blocks a lane, what traffic control should be set up around the scene?

Relevant documents: SSP-HB-2008

- tsquery: `'event' | 'evt' | '000233' | 'block' | 'lane' | 'traffic' | 'control' | 'set' | 'around' | 'scene'`
- **fts_or** (first hit 3, 0.0318 s): MUTCD-11-6O#p092#c00, TIM-PR-TC-2008#p004#c02, SSP-HB-2008#p006#c20*, SSP-FOG-2010#p006#c00, TIM-PR-TC-2008#p011#c01

### arms d6: the driver of a wrecked car that blocks a lane cannot move it, who is allowed to remove it?

Relevant documents: TIM-HB-2010, TIM-PR-TC-2008

- tsquery: `'driver' | 'wreck' | 'car' | 'block' | 'lane' | 'cannot' | 'move' | 'allow' | 'remov'`
- **fts_or** (first hit -, 0.0204 s): QC-LAWS-2009#p006#c05, QC-LAWS-2009#p002#c00, QC-LAWS-2009#p004#c11, TIM-BP-2010#p003#c40, QC-LAWS-2009#p004#c09
